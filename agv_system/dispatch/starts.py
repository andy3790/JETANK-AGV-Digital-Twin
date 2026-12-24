"""Dispatch START_AUTO adaptation between the authenticated 3A and 5B ports."""

from collections import OrderedDict, deque
from dataclasses import dataclass, replace

from agv_system.control import Ack, Message, Record
from agv_system.control.protocol import identifier, validate
from agv_system.transport import new_id

from .route import canonical


HISTORY = 32


def move_message(message):
    return replace(message, payload=dict(message.payload, task="MOVE_TO_AREA"))


@dataclass(frozen=True)
class StartRejected(Record):
    command_id: str | None
    expected_mission_id: str | None


class Audit:
    """Compare 2A acquisitions and 2B writes to the independent 4B issue log."""

    def __init__(self):
        self.approvals = deque(maxlen=HISTORY)
        self.starts = OrderedDict()
        self.acquired = deque(maxlen=HISTORY)
        self.missions = deque(maxlen=HISTORY)
        self.total = self.duplicates = self.nonzero = self.unapproved = 0
        self.replays = self.rejected = 0
        self.last_rejection = None

    def issued(self, start):
        self.starts[start.mission_id] = start.request.request_id
        if len(self.starts) > HISTORY:
            self.starts.popitem(last=False)

    def observe(self, cycle):
        for r in cycle.result.records:
            if r.type == "ACQUIRING":
                request = self.starts.get(r.mission_id)
                if request in self.acquired or r.mission_id in self.missions or request is None:
                    self.duplicates += 1
                self.acquired.append(request)
                self.missions.append(r.mission_id)
                self.total += 1
        for output in cycle.outputs:
            if any(output.pwm):
                self.nonzero += 1
                mid = output.permit.mission_id if output.permit else None
                if mid not in self.missions or self.starts.get(mid) not in self.approvals:
                    self.unapproved += 1

    def view(self):
        return dict(missions=self.total, duplicates=self.duplicates, nonzero=self.nonzero,
                    unapproved=self.unapproved, replays=self.replays, rejected=self.rejected,
                    last_rejection=self.last_rejection)


class StartHistory:
    """Keep only issued commands and their actual 2A replies for this boot."""

    def __init__(self):
        self.recent = OrderedDict()

    def update(self, issued, acks):
        for ack in acks:
            cid = ack.command_id
            if cid in self.recent:
                original, prior = self.recent[cid]
                if prior.result == "ACCEPTED" and ack.result in ("APPLIED", "ABORTED"):
                    self.recent[cid] = original, ack
            elif issued and cid == issued.command_id:
                self.recent[cid] = issued, ack
                if len(self.recent) > HISTORY:
                    self.recent.popitem(last=False)


class StartBatch:
    """At most one new proposal per cycle. Leave hazards and timer processing to 5B."""

    def __init__(self, events, dispatch, status, history, audit, now):
        self.status, self.audit, self.now = status, audit, now
        self.inputs, self.replies, self.records = [], [], []
        self.first = None
        self.copies = 0
        self.issued = None
        pending = dispatch.issued if dispatch and dispatch.phase == "QUEUED" else None
        for msg in events:
            if (not isinstance(msg, Message) or msg.topic != "cmd/control"
                    or msg.retained is not False or type(msg.payload) is not dict):
                self.inputs.append(msg)
                continue
            body = msg.payload
            cid = body.get("command_id")
            previous = history.recent.get(cid) if identifier(cid) else None
            matches = pending and cid == pending.command_id
            wrong_id = (pending and not previous and not matches
                        and body.get("mission_id") == pending.mission_id)
            if not (matches or previous or body.get("op") == "START_AUTO"):
                self.inputs.append(msg)
                continue
            error = validate(msg.topic, body)
            if error:
                # 2A validates before checking IDs. 2B must see the raw
                # malformed input even if it claims an existing command ID.
                self.inputs.append(msg)
                self.reject(body, error, pending if matches or wrong_id else None, reply=False)
                if matches or wrong_id:
                    dispatch.abort(error)
            elif previous:
                issued, ack = previous
                if canonical(body) != issued.body:
                    self.reject(body, "ID_CONFLICT", issued)
                else:
                    audit.replays += 1
                    if status.mission_id == issued.mission_id:
                        # 5B recognizes its active local message and lets 2A
                        # replay the ACK. No plan, fix or new deadline.
                        self.inputs.append(move_message(msg))
                    else:
                        # 5B remembers only the last start. Never inject an old
                        # proposal into a later mission or another acquisition.
                        self.replies.append(ack)
            elif wrong_id:
                dispatch.abort("START_MISMATCH")
                self.reject(body, "START_MISMATCH", pending)
            elif matches:
                if canonical(body) != pending.body:
                    dispatch.abort("ID_CONFLICT")
                    self.reject(body, "ID_CONFLICT", pending)
                elif self.first is None:
                    self.first = msg
                    self.issued = pending
                    self.position = len(self.inputs)
                else:
                    self.copies += 1
                    audit.replays += 1
            else:
                self.reject(body, "BUSY" if status.mission_id else "NO_APPROVAL")
        if self.first and dispatch.phase != "QUEUED":
            # Conflicting copies in the first delivery invalidate the whole start.
            self.reject(self.first.payload, dispatch.reason, pending)
            self.first = None

    def reject(self, body, reason, issued=None, *, reply=True):
        s = self.status
        cid, mid = body.get("command_id"), body.get("mission_id")
        if reply and identifier(cid):
            self.replies.append(Ack(s.boot_id, s.connection_id, s.session_id, cid,
                                    "REJECTED", reason, s.state, s.state_rev, s.drive_epoch))
        self.records.append(StartRejected(
            new_id(), s.boot_id, s.run_id, s.environment_id, s.map_version,
            mid if identifier(mid) else None, s.state_rev, s.drive_epoch,
            "START_REJECTED", reason, self.now, cid if identifier(cid) else None,
            issued.mission_id if issued else None))
        self.audit.rejected += 1
        self.audit.last_rejection = reason

    def finish(self, step, history):
        # Keep both sets of replies when a stop decision takes a second cycle.
        acks = tuple(a for c in step.cycles for a in c.result.acks)
        if self.first and step.rejection:
            # A local 5B preflight rejection may precede the 2A command path.
            replied = any(a.command_id == self.issued.command_id for a in acks)
            self.reject(self.first.payload, step.rejection, self.issued, reply=not replied)
        acks += tuple(self.replies)
        history.update(self.issued, acks)
        if self.copies:
            original = next(a for a in acks if a.command_id == self.issued.command_id)
            acks += (original,) * self.copies
        return acks
