"""Serialized RPi route decisions. No HTTP input can supply a route, fix or event."""

from copy import deepcopy
from dataclasses import asdict, dataclass, replace
import json

from agv_system.console import DestinationRequest
from agv_system.control import Status
from agv_system.control.protocol import validate
from agv_system.missions import Leg, MoveToArea, Outcome
from agv_system.navigation import BlockEvent, Fix, Rejected, RoadGraph, Run
from agv_system.safety import SegmentBlocked
from agv_system.transport import new_id


def require(condition, reason):
    if not condition:
        raise Rejected(reason)


@dataclass(frozen=True)
class MockCapabilities:
    """Additional local capabilities of the synthetic adapter, never advertised by 2A."""
    turns: frozenset[str] = frozenset()
    move_to_area: bool = False
    max_pwm: float = 0.


def canonical(data):
    """Same JSON identity as 2A. Don't equate True, 1 and 1.0."""
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)


@dataclass(frozen=True)
class IssuedStart:
    """Captured from the RPi outbox, before the packet is handed to 3A."""
    command_id: str
    mission_id: str
    body: str
    request: DestinationRequest
    route: str


def same_run(run, obj):
    return all(getattr(obj, key) == value for key, value in asdict(run).items())


def online(s):
    return (s.link_ok is True and s.link_state == "ONLINE" and s.authority == "REMOTE"
            and bool(s.connection_id and s.session_id))


class Dispatch:
    """One active run on an already opened 7A graph. Caller owns serialization."""

    SELECTABLE = {"IDLE", "ALTERNATIVE", "LEG_COMPLETE", "ARRIVED", "CANCELLED", "ABORTED"}

    def __init__(self, graph: RoadGraph, run: Run, capabilities=MockCapabilities()):
        self.graph, self.run, self.capabilities = graph, run, capabilities
        self.request = self.route = self.command_id = self.plan = None
        self.issued = None
        self.outcome = self.blocked = None
        self._block_ids = set()
        self.cancelled = False
        self._set("IDLE")

    def _set(self, phase, reason=""):
        self.phase, self.reason, self.token = phase, reason, new_id()

    def view(self):
        return dict(phase=self.phase, reason=self.reason, token=self.token,
                    request_id=self.request.request_id if self.request else None,
                    preview=deepcopy(self.route),
                    mission_id=self.plan.leg.mission_id if self.plan else None,
                    outcome=asdict(self.outcome) if self.outcome else None,
                    block=asdict(self.blocked) if self.blocked else None)

    def _session(self, s: Status):
        r = self.request
        require(online(s), "OFFLINE")
        require(same_run(self.run, s) and same_run(self.run, r), "RUN_OR_MAP_CHANGED")
        require((s.connection_id, s.session_id) == (r.connection_id, r.session_id), "OWNER_CHANGED")
        caps = self.capabilities
        require("FOLLOW_LINE" in s.capabilities and caps.move_to_area is True
                and type(caps.max_pwm) in (int, float) and 0 < caps.max_pwm <= 1,
                "UNSUPPORTED_CAPABILITY")

    def _ready(self, s):
        self._session(s)
        require(s.state == "AUTO_READY" and not s.inhibits and not s.mission_id
                and s.motor_output == "ZERO_CONFIRMED", "NOT_READY")
        require((s.drive_epoch, s.state_rev) == (self.request.drive_epoch, self.request.state_rev),
                "STALE_CONTEXT")

    def _search(self, fix, now, *, previous=None):
        options = dict(agv_now_ms=now, supported_turns=self.capabilities.turns)
        args = self.run, fix, self.request.destination_id
        if previous is None:
            route = self.graph.preview(*args, **options)
        else:
            route = self.graph.recheck(*args, previous, **options)
        # The mock can transition through a simulated fork, then run one
        # single-line leg at a time. Never invent a stop at a marker/junction.
        require(route["source"] in ("synthetic", "double") and
                all(e["stop_id"] and e["area_id"] and e["direction"] == "forward"
                    for e in route["segments"]), "UNSUPPORTED_SEGMENT")
        return route

    def preview(self, request: DestinationRequest, s, fix: Fix, now):
        require(self.phase in self.SELECTABLE, "BUSY")
        self.request = request
        self.issued = None
        self.route = self.plan = self.command_id = self.outcome = self.blocked = None
        self.cancelled = False
        try:
            self._ready(s)
            self.route = self._search(fix, now)
            self._profile = self.capabilities
        except Rejected as exc:
            self.abort(str(exc))
            raise
        self._set("PREVIEW")
        return self.view()

    def abort(self, reason):
        self.route = None
        self._set("ABORTED", reason)

    def cancel(self):
        self.cancelled = True
        if self.phase in {"RUNNING", "STOPPING"}:
            self._set("STOPPING", "OPERATOR_STOP")
        else:
            self.route = None
            self._set("CANCELLED", "OPERATOR_STOP")

    def stopping(self, reason):
        if self.phase == "RUNNING":
            self._set("STOPPING", reason)

    def recheck(self, req, s, fix, now):
        require(self.phase in {"PREVIEW", "APPROVED", "QUEUED"}, "NO_PREVIEW")
        require(replace(req, request_id=self.request.request_id) == self.request, "REQUEST_CHANGED")
        try:
            self._ready(s)
            require(self.capabilities == self._profile, "CAPABILITIES_CHANGED")
            self._search(fix, now, previous=self.route)
        except Rejected as exc:
            self.abort(str(exc))
            raise

    def approve(self, req, s, fix, now):
        require(self.phase == "PREVIEW", "NO_PREVIEW")
        self.recheck(req, s, fix, now)
        self._approved_request = self.request
        self._approved_route = canonical(self.route)
        self._set("APPROVED")

    def queue_start(self, req, s, fix, now, submit):
        require(self.phase == "APPROVED", "APPROVAL_REQUIRED")
        self.recheck(req, s, fix, now)
        self.command_id = submit()
        self._set("QUEUED")
        return self.command_id

    def bind_start(self, body):
        """Only the trusted 4B publisher calls this, once per queued start."""
        require(self.phase == "QUEUED" and self.issued is None, "NO_APPROVAL")
        req = self._approved_request
        require(not validate("cmd/control", body) and body["op"] == "START_AUTO"
                and body["command_id"] == self.command_id and body["run_id"] == req.run_id
                and body["boot_id"] == req.boot_id and body["connection_id"] == req.connection_id
                and body["session_id"] == req.session_id and body["expected_rev"] == req.state_rev
                and body["max_pwm"] == self._profile.max_pwm
                and body["loss_policy"] == "STOP" and body["task"] == "FOLLOW_LINE",
                "START_MISMATCH")
        self.issued = IssuedStart(self.command_id, body["mission_id"], canonical(body),
                                  req, self._approved_route)
        return self.issued

    def prepare(self, body, s, fix, now):
        """Consume only the exact start emitted by the RPi for this approval."""
        issued = self.issued
        require(self.phase == "QUEUED" and issued is not None, "NO_APPROVAL")
        try:
            require(canonical(body) == issued.body, "ID_CONFLICT")
            require(self.request == issued.request and canonical(self.route) == issued.route,
                    "APPROVAL_CHANGED")
            self.recheck(issued.request, s, fix, now)
        except Rejected as exc:
            self.abort(str(exc))
            raise
        e = self.route["segments"][0]
        leg = Leg(**asdict(self.run), mission_id=issued.mission_id, drive_epoch=issued.request.drive_epoch,
                  segment_id=e["segment_id"], direction=e["direction"])
        self.plan = MoveToArea(leg, e["area_id"], e["stop_id"], self._profile.max_pwm, 8000)
        self._start_ms, self._start_frame = now, fix.frame_id
        self._set("RUNNING")
        return self.plan

    def check_motion(self, s):
        self._session(s)
        leg = self.plan.leg
        require((s.mission_id, s.drive_epoch) == (leg.mission_id, leg.drive_epoch)
                and self.capabilities == self._profile, "CONTEXT_CHANGED")
        require(self.graph.snapshot()["revision"] == self.route["revision"], "MAP_CHANGED")

    def accept_block(self, event: SegmentBlocked, now):
        """Trusted AGV input only. Block the observed directed edge, never clear it here."""
        if isinstance(event, SegmentBlocked) and event.event_id in self._block_ids:
            return False
        require(self.phase in {"RUNNING", "STOPPING"} and self.blocked is None
                and isinstance(event, SegmentBlocked), "NO_ACTIVE_SEGMENT")
        leg = self.plan.leg
        require(event.type == "SEGMENT_BLOCKED" and event.reason == "OBSTACLE"
                and same_run(self.run, event) and event.event_id and event.candidate_id
                and (event.mission_id, event.drive_epoch, event.segment_id, event.direction,
                     event.checkpoint_id) == (leg.mission_id, leg.drive_epoch, leg.segment_id,
                                               leg.direction, self.plan.stop_id), "BLOCK_MISMATCH")
        require(all(type(x) is int and x >= 0 for x in (
            event.drive_epoch, event.frame_id, event.capture_ms, event.occurred_ms, now))
            and event.frame_id > self._start_frame
            and self._start_ms < event.capture_ms <= event.occurred_ms <= now < event.capture_ms + 200,
            "STALE_BLOCK")
        edge = next(e for e in self.graph.snapshot()["segments"] if e["segment_id"] == leg.segment_id)
        old = edge["block_event"]
        seq = old["sequence"] + 1 if old else 1
        self.graph.block(BlockEvent(self.run, leg.segment_id, seq, True))
        self._block_ids.add(event.event_id)
        self.blocked = event
        self._set("STOPPING", "OBSTACLE")
        return True

    def finish(self, event: Outcome, s):
        """Only a 5B upper outcome can close the leg. A fresh fix must follow the stop."""
        if self.phase not in {"RUNNING", "STOPPING"} or event.plan != self.plan:
            return
        self.outcome = event
        if (not event.zero_confirmed or not event.stop_request_id or s.motor_output != "ZERO_CONFIRMED"
                or s.drive_epoch != self.plan.leg.drive_epoch + 1 or s.state_rev != event.state_rev
                or s.mission_id):
            return self.abort("STOP_UNCONFIRMED")
        if self.cancelled or event.type == "CANCELLED":
            self._set("CANCELLED", "OPERATOR_STOP")
            return
        if self.blocked and event.type == "ABORTED" and event.reason in ("OBSTACLE", "COLLISION_UNSAFE"):
            self._set("WAIT_FIX", "OBSTACLE")
        elif (not self.blocked and event.type == "COMPLETED"
              and event.reason == "DESTINATION_REACHED"):
            self._set("WAIT_FIX", "VERIFY_STOP")
        else:
            self.abort(event.reason)

    def confirm(self, s, fix, now):
        """Called after the matching stop reply. No output or automatic start."""
        if self.phase != "WAIT_FIX":
            return
        try:
            self._session(s)
            require(s.state_rev == self.outcome.state_rev and s.motor_output == "ZERO_CONFIRMED"
                    and not s.mission_id and self.capabilities == self._profile, "STOP_CONTEXT_CHANGED")
            if now - self.outcome.occurred_ms >= 500:
                raise Rejected("NO_POST_STOP_FIX")
            if fix is None or fix.capture_ms <= self.outcome.occurred_ms:
                return
            require(fix.run == self.run and fix.confirmed is True and 0 <= now - fix.capture_ms < 200
                    and type(fix.frame_id) is int and fix.frame_id > self._start_frame,
                    "UNCERTAIN_POSITION")
            if self.blocked:
                require(s.state == "BLOCKED" and s.inhibits == ("BLOCKED",), "STOP_CONTEXT_CHANGED")
                self.route = self._search(fix, now)
                self._set("ALTERNATIVE", "REAPPROVAL_REQUIRED")
                return
            e = self.route["segments"][0]
            require(s.state == "STANDBY" and not s.inhibits
                    and self.graph.snapshot()["revision"] == self.route["revision"]
                    and (fix.node_id, fix.direction, fix.approach) == (e["end"], e["direction"], e["exit"]),
                    "STOP_MISMATCH")
            if self.plan.stop_id == self.request.destination_id:
                self._set("ARRIVED", "DESTINATION_REACHED")
            else:
                self.route = self._search(fix, now)
                self._set("LEG_COMPLETE", "REAPPROVAL_REQUIRED")
        except Rejected as exc:
            self.abort(str(exc))
