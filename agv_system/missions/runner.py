"""Local, motor-double-only MOVE_TO_AREA adapter over the public 2B service."""

from dataclasses import dataclass, replace
from math import isfinite
from typing import Callable
from uuid import uuid4

from agv_system.areas import AreaObserver, Observations
from agv_system.control import Message, State
from agv_system.control.protocol import validate
from agv_system.edge import Cycle, DriveService, FrameFeed, MotorDouble, Policy, Steering

from .arrival import Decision, MoveToArea, RouteFix, StopTracker
from .junction import competing_lines


@dataclass(frozen=True)
class Outcome:
    event_id: str
    plan: MoveToArea
    type: str
    reason: str
    occurred_ms: int
    state_rev: int
    stop_request_id: str | None
    zero_confirmed: bool
    physical_stop: str = "UNKNOWN"


@dataclass(frozen=True)
class MissionStep:
    cycles: tuple[Cycle, ...]
    phase: str
    reason: str
    event: Outcome | None = None
    rejection: str | None = None


@dataclass(frozen=True, kw_only=True)
class _Sample(Steering):
    decision: Decision


def _valid_pwm(pair, limit):
    if (type(pair) is not tuple or len(pair) != 2
            or any(type(v) not in (int, float) or not isfinite(v) for v in pair)):
        return False
    # Match MotorDouble's six-decimal inner-track envelope before zeroing.
    outer = max(0., round(max(pair), 6))
    floor = -round(min(.18, .45 * outer), 6)
    return all(floor <= v <= limit for v in pair)


def _policy(base, plan, start_ms, locate):
    # Worker-local state. Nothing is reset underneath an in-flight inference.
    observer = AreaObserver()
    tracker = StopTracker(plan, start_ms)
    last_outer = slow_limit = None

    def infer(frame, speed, clock):
        nonlocal last_outer, slow_limit
        o = observer.observe(frame)
        if competing_lines(frame):
            decision = Decision("ABORT", "UNPLANNED_FORK", 0.)
        else:
            fix = locate(o)
            decision = tracker.update(clock(), o, fix)
        # MatDrive may still be ramping up below half the requested ceiling.
        # Latch once so a SLOW request cannot raise PWM or halve it repeatedly.
        if decision.phase == "SLOW":
            if slow_limit is None:
                slow_limit = min(decision.max_pwm, (last_outer or 0.) * .5)
            if slow_limit > 0:
                decision = replace(decision, max_pwm=slow_limit)
            else:
                decision = Decision("ABORT", "NO_APPROACH_OUTPUT", 0.)
        limit = min(speed, decision.max_pwm or slow_limit or speed * .5)
        lane = base(frame, limit, clock)
        pwm = lane.pwm
        if pwm is not None:
            if not _valid_pwm(pwm, limit):
                raise ValueError("invalid policy output")
            if decision.max_pwm == 0:
                pwm = (0., 0.)
        last_outer = max(pwm) if pwm else None
        return _Sample(lane.path_ok, pwm, lane.cause, lane.rejoin, decision=decision)

    return infer


def _starts(event):
    return (isinstance(event, Message) and event.topic == "cmd/control"
            and type(event.payload) is dict and event.payload.get("op") == "START_AUTO")


def _follow_line(message):
    return replace(message, payload=dict(message.payload, task="FOLLOW_LINE"))


class MissionRunner:
    """Call step serially, including empty batches. Only 2B writes to the motor."""

    def __init__(self, boot_id: str, *, frames: FrameFeed, motor: MotorDouble, records,
                 clock: Callable[[], int], policy_factory: Callable[[], Policy],
                 locate: Callable[[Observations], RouteFix | None], mock_max_pwm=None):
        self._clock, self._motor = clock, motor
        self._plan = self._view = None
        self._last_start = None
        self._phase, self._reason = "IDLE", ""
        self._stop = self._pending = None

        def factory():
            base = policy_factory()
            if self._plan is None or self.status.state == State.BLOCKED:
                return base
            return _policy(base, self._plan, self._started, locate)

        self._drive = DriveService(boot_id, frames=frames, motor=motor, records=records,
                                   clock=clock, policy_factory=factory, mock_max_pwm=mock_max_pwm)

    @property
    def status(self):
        return self._drive.result.status

    def start(self, *, locked, checks_ok, interrupted_run_id=None):
        return self._drive.start(locked=locked, checks_ok=checks_ok,
                                 interrupted_run_id=interrupted_run_id)

    def wait_inference(self, timeout=10.):
        self._drive.wait_inference(timeout)

    def close(self):
        self._drive.close()

    def _preflight(self, request, fix, start, now):
        if self._plan:
            return "BUSY"
        if not isinstance(request, MoveToArea) or start is None:
            return "EXPECTED_ONE_MOVE_TO_AREA"
        s, leg, body = self.status, request.leg, start.payload
        if (s.state != State.AUTO_READY or s.motor_output != "ZERO_CONFIRMED"
                or not s.link_ok or s.inhibits):
            return "NOT_READY"
        if ((s.boot_id, s.run_id, s.environment_id, s.map_version, s.drive_epoch)
                != (leg.boot_id, leg.run_id, leg.environment_id, leg.map_version, leg.drive_epoch)):
            return "CONTEXT_MISMATCH"
        if (body["task"] != "MOVE_TO_AREA" or body["loss_policy"] != "STOP"
                or body["run_id"] != leg.run_id or body["mission_id"] != leg.mission_id
                or body["max_pwm"] != request.max_pwm):
            return "START_MISMATCH"
        if not isinstance(fix, RouteFix) or self._view is None:
            return "NO_FIX"
        if fix.matches:
            return "ALREADY_AT_CANDIDATE"
        return fix.error(leg, self._view, now)

    def _route_starts(self, events, request, fix, now):
        """Filter only valid new proposals. Leave schema errors in the 2B batch."""
        batch, proposals = [], []
        rejection = None
        retry = False
        for event in events:
            if not _starts(event) or event.retained is not False:
                batch.append(event)
                continue
            event = replace(event, payload=event.payload.copy())
            error = validate(event.topic, event.payload)
            if error:
                # 2A checks syntax before the ID cache. 2B must see a new
                # rejection even on a tick with an otherwise valid permit.
                rejection = error
                batch.append(event)
            elif (self._last_start is not None
                  and event.payload["command_id"] == self._last_start[0].payload["command_id"]):
                original, plan = self._last_start
                if event != original or (request is not None and request != plan):
                    rejection = rejection or "ID_CONFLICT"
                else:
                    # Only 2A supplies the cached ACCEPTED/APPLIED/ABORTED.
                    batch.append(_follow_line(event))
                    retry = True
            else:
                proposals.append((len(batch), event))
        if proposals or (request is not None and not retry):
            position, start = proposals[0] if len(proposals) == 1 else (None, None)
            rejection = rejection or self._preflight(request, fix, start, now)
            if not rejection:
                batch.insert(position, _follow_line(start))
                return tuple(batch), start, None
        return tuple(batch), None, rejection

    def step(self, *events, request: MoveToArea | None = None, fix: RouteFix | None = None):
        """Pair one local START_AUTO with an immutable request and latest ready-frame fix."""
        now = self._clock()
        events, starting, rejection = self._route_starts(events, request, fix, now)
        if starting:
            self._plan, self._started = request, now
            self._deadline_ms = now + request.timeout_ms
            self._stop_command = None
            self._slow_output = False

        timed_out = self._plan and not self._stop and now >= self._deadline_ms
        if timed_out:
            events += (self._stop_message("MISSION_TIMEOUT"),)
        cycle = self._drive.step(*events)
        cycles = [cycle]
        s = self.status
        if s.state != State.AUTO_READY:
            self._view = None
        elif cycle.view:
            self._view = cycle.view
        if starting:
            if s.state != State.AUTO_ACQUIRE or s.mission_id != request.leg.mission_id:
                self._plan = None
                rejection = next((a.reason for a in cycle.result.acks if a.result == "REJECTED"),
                                 "START_NOT_ACCEPTED")
            else:
                self._last_start = starting, request
                self._phase, self._reason = "ACQUIRING", "START_AUTO"

        if self._plan and not self._stop:
            if timed_out:
                self._pending = "ABORTED", "MISSION_TIMEOUT"
            if s.state in (State.AUTO_ACQUIRE, State.AUTO_ACTIVE):
                self._advance(cycles)
            if self.status.state == State.STOPPING:
                self._begin_barrier(cycles[-1])

        event = None
        if self._stop:
            self._during_barrier(cycles[-1])
            if not self._drive.result.stop:
                event = self._finish(cycles[-1])
        return MissionStep(tuple(cycles), self._phase, self._reason, event, rejection)

    def _stop_message(self, reason):
        self._stop_command = uuid4().hex
        return Message("cmd/stop", dict(op="STOP", reason=reason, command_id=self._stop_command))

    def _advance(self, cycles):
        c = cycles[0]
        if not isinstance(c.steering, _Sample) or c.observation is None:
            return
        d = c.steering.decision
        if d.phase == "ABORT":
            self._pending = "ABORTED", d.reason
        elif self.status.state != State.AUTO_ACTIVE:
            return
        elif d.phase == "REQUEST_STOP":
            if self._slow_output and c.observation.path_ok:
                self._pending = "COMPLETED", "DESTINATION_REACHED"
            else:
                self._pending = "ABORTED", "NO_SLOW_APPROACH"
        else:
            self._phase, self._reason = d.phase, d.reason
            if d.phase == "SLOW":
                self._slow_output = any(w.reason == "apply" and 0 < max(w.pwm) <= d.max_pwm
                                        for w in c.outputs)
            return
        # This very inference already requested zero. Issue an independent
        # correlated STOP, never infer its success from PWM alone.
        cycles.append(self._drive.step(self._stop_message(d.reason)))

    def _begin_barrier(self, cycle):
        result = cycle.result
        self._stop = result.stop
        self._phase = "STOPPING"
        record = next((r for r in result.records if r.type in ("ABORTED", "CANCELLED")), None)
        if not self._pending or result.status.inhibits:
            self._pending = (record.type, record.reason) if record else ("ABORTED", "INTERRUPTED")
        if self._pending[0] == "COMPLETED":
            issued = any(a.command_id == self._stop_command and a.result == "ACCEPTED"
                         for a in result.acks)
            zero = any(w.stop_id == self._stop.stop_id and w.epoch == self._stop.drive_epoch
                       and w.reason == "stop" and w.pwm == (0., 0.) for w in cycle.outputs)
            if not (issued and zero and self._stop.drive_epoch == self._plan.leg.drive_epoch + 1):
                self._pending = "ABORTED", "STOP_NOT_ISSUED"

    def _during_barrier(self, cycle):
        # A separate operator STOP takes precedence even on the reply tick.
        if self.status.inhibits and self._pending[0] != "ABORTED":
            self._pending = "ABORTED", self.status.inhibits[0]
        elif (self._pending[0] == "COMPLETED"
              and any(a.result == "ACCEPTED" and a.command_id != self._stop_command
                      for a in cycle.result.acks)):
            self._pending = "CANCELLED", "OPERATOR_STOP"
        elif self._pending[0] == "COMPLETED" and cycle.ms >= self._deadline_ms:
            # Use the 2B processing timestamp, including on the reply tick.
            # Keep the original stop and its independent confirmation deadline.
            self._pending = "ABORTED", "MISSION_TIMEOUT"
        self._reason = "WAIT_STOP_OUTPUT" if self._pending[0] == "COMPLETED" else self._pending[1]

    def _finish(self, cycle):
        s = self.status
        zero = (s.motor_output == "ZERO_CONFIRMED" and not any(self._motor.pwm)
                and cycle.ms < self._stop.deadline_ms)
        kind, reason = self._pending
        if not zero:
            kind, reason = "ABORTED", "STOP_UNCONFIRMED"
        elif kind == "COMPLETED":
            applied = any(a.command_id == self._stop_command and a.result == "APPLIED"
                          and a.drive_epoch == self._stop.drive_epoch for a in cycle.result.acks)
            if (not applied or s.state != State.STANDBY or s.inhibits or not s.link_ok
                    or s.run_id != self._plan.leg.run_id or s.drive_epoch != self._stop.drive_epoch):
                kind, reason = "ABORTED", "STOP_CONTEXT_CHANGED"
        event = Outcome(self._stop.stop_id + ":MOVE_TO_AREA", self._plan, kind, reason,
                        cycle.ms, s.state_rev, self._stop.stop_id, zero)
        self._phase, self._reason = kind, reason
        self._plan = self._stop = self._pending = None
        return event
