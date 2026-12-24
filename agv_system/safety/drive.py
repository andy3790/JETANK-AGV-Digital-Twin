"""One virtual leg, with the v1.1 controller as the sole authority and clock."""

from dataclasses import dataclass, replace
from weakref import WeakValueDictionary

from agv_system.areas import AreaObserver, Observations
from agv_system.control import (
    Connected, Controller, Disconnected, Fault, Message, Observation, Obstacle, Record, Result, State,
    VerifiedMockSegment,
)
from agv_system.control.protocol import identifier, uint, validate, validate_mock
from agv_system.edge import Frame
from agv_system.edge.motor import local_stop
from agv_system.missions import Decision, Leg, MoveToArea, RouteFix, StopTracker, competing_lines

from .motor import VirtualMotor
from .passage import CRUISE, SLOW, Collision, Passage, assess, predict_passage


_INPUT_ERRORS = ("BAD_PAYLOAD", "OUT_OF_RANGE")


@dataclass(frozen=True, kw_only=True)
class VirtualProfile:
    """Boot-scoped test attestations, never an operational capability."""
    boot_id: str
    segment: VerifiedMockSegment
    area_id: str
    direction: str
    field_stop_checked: bool = False
    camera_checked: bool = False
    route_checked: bool = False
    checkpoint_checked: bool = False
    sensor_checked: bool = False
    ego_checked: bool = False
    braking_checked: bool = False

    def verified_for(self, boot_id):
        validate_mock(self.segment)
        return (self.segment is not None and self.boot_id == boot_id
                and identifier(self.area_id) and self.direction in ("forward", "reverse")
                and all(x is True for x in (
                    self.field_stop_checked, self.camera_checked, self.route_checked,
                    self.checkpoint_checked, self.sensor_checked, self.ego_checked,
                    self.braking_checked)))


@dataclass(frozen=True)
class LocalFrame:
    """A single lane and passage result plus same-frame 5A/5B evidence."""
    observations: Observations
    fix: RouteFix | None
    passage: Passage | None
    path_ok: bool
    sensor_ok: bool
    # Optional intervening stop camera sample. It can veto, never grant motion.
    prior: tuple[Observations, RouteFix] | None = None

    @classmethod
    def from_frame(cls, frame: Frame, leg: Leg, *, observer: AreaObserver, locate,
                   experiment, speed_mps, yaw_rate_rps, path_ok, sensor_ok):
        """Offline worker. Freeze leg before starting, use a new observer per epoch."""
        observations = observer.observe(frame)
        fix = locate(observations)
        if competing_lines(frame):
            fix = None
        passage = predict_passage(experiment, frame, leg, speed_mps=speed_mps,
                                  yaw_rate_rps=yaw_rate_rps)
        return cls(observations, fix, passage, path_ok, sensor_ok)


@dataclass(frozen=True)
class SegmentBlocked(Record):
    segment_id: str
    direction: str
    checkpoint_id: str
    frame_id: int
    capture_ms: int
    candidate_id: str


class SafetyDrive:
    """Serialize step calls including empty timer batches. Motor double only."""

    def __init__(self, boot_id: str, *, mock_max_pwm=None, profile: VirtualProfile | None = None):
        self._profile = (profile if type(profile) is VirtualProfile
                         and profile.verified_for(boot_id) else None)
        self._fsm = Controller(boot_id, mock_max_pwm=mock_max_pwm,
                               mock_segment=self._profile.segment if self._profile else None)
        self._result = self._fsm.step(0)
        self._rejections = WeakValueDictionary()
        self.motor = VirtualMotor(boot_id, mock_max_pwm)
        self.output = None
        self._now = 0
        self._tracker = self._plan = None
        self._last_frame = self._last_capture = -1
        self._slow_limit = None
        self._tracking = False
        self._end_ms = None
        self.decision = None

    @property
    def status(self):
        return self._result.status

    @property
    def leg(self) -> Leg | None:
        return self._plan.leg if self._plan else None

    def _start(self, result, events):
        # Only 2A's actual transition creates a plan. A cached ACCEPTED ACK
        # by itself cannot reset the timer or the approach history.
        s = result.status
        start = next(e.payload for e in events
                     if isinstance(e, Message) and e.topic == "cmd/control"
                     and e.retained is False and not validate(e.topic, e.payload)
                     and e.payload["command_id"] == s.last_command_id)
        profile = self._profile
        leg = Leg(boot_id=s.boot_id, drive_epoch=s.drive_epoch, run_id=s.run_id,
                  mission_id=s.mission_id, environment_id=s.environment_id,
                  map_version=s.map_version, segment_id=s.segment_id, direction=profile.direction)
        self._started = self._now
        self._end_ms = self._started + start["mission_timeout_ms"]
        self._plan = MoveToArea(leg, profile.area_id, profile.segment.checkpoint_id,
                                start["max_pwm"], start["mission_timeout_ms"])
        self._tracker = StopTracker(self._plan, self._started)
        self._since = self._started
        self._slow_limit = None
        self._tracking = False

    def _sync_plan(self, result, events):
        s = result.status
        if s.loss_policy == "TO_CHECKPOINT" and s.state == State.AUTO_ACQUIRE and not self._plan:
            self._start(result, events)
        elif s.state == State.AUTO_LOCAL and self.status.state != State.AUTO_LOCAL:
            self._plan = replace(self._plan, leg=replace(self.leg, drive_epoch=s.drive_epoch))
            self._tracker = StopTracker(self._plan, self._started)
            self._since = self._now
            # Retain only restrictions. Never reuse old hits or a prior CLEAR.
            self._end_ms = self._now + s.remaining_local_ms + self._profile.segment.braking_ms
        elif not s.mission_id:
            self._plan = self._tracker = self._end_ms = None

    def _track(self, o, fix):
        if (not isinstance(o, Observations) or not uint(o.frame_id) or not uint(o.capture_ms)
                or o.frame_id <= self._last_frame
                or o.capture_ms <= max(self._since, self._last_capture)
                or not 0 <= self._now - o.capture_ms < 200):
            return Decision("ABORT", "STALE_FRAME", 0.)
        self._last_frame, self._last_capture = o.frame_id, o.capture_ms
        if (type(o.stops) is not tuple or type(o.areas) is not tuple
                or o.stop_evidence not in ("observed", "no_supported_point", "local_line_unavailable")
                or bool(o.stops) != (o.stop_evidence == "observed")
                or any(not all(uint(v) and v < 224 for v in point.center_px) for point in o.stops)):
            return Decision("ABORT", "INVALID_STOP_EVIDENCE", 0.)
        if self._tracking and not o.stops:
            return Decision("ABORT", "STOP_LOST", 0.)
        decision = self._tracker.update(self._now, o, fix)
        self._tracking = bool(o.stops)
        if decision.phase == "SLOW" and self._slow_limit is None:
            previous = max(self.motor.pwm)
            if not previous:
                return Decision("ABORT", "NO_APPROACH_OUTPUT", 0.)
            self._slow_limit = min(decision.max_pwm, previous * .5)
        if self._slow_limit is not None and decision.max_pwm:
            decision = replace(decision, max_pwm=min(self._slow_limit, decision.max_pwm))
        return decision

    def _observe(self, sample):
        if sample.prior is not None:
            self.decision = self._track(*sample.prior)
            if self.decision.phase != "APPROACH":
                return Fault("INVALID_APPROACH_HISTORY"), Collision.UNKNOWN, None
        o, fix = sample.observations, sample.fix
        self.decision = d = self._track(o, fix)
        if d.reason == "STALE_FRAME":
            return Fault("STALE_FRAME"), Collision.STALE, None
        candidate = SLOW if self._slow_limit is not None else CRUISE
        collision = assess(sample.passage, self.leg, o.frame_id, o.capture_ms, self._now, candidate)
        if sample.sensor_ok is not True:
            collision = Collision.UNKNOWN
        route_ok = d.phase != "ABORT"
        arrived = self._plan.stop_id if d.phase == "REQUEST_STOP" else None
        # Only a slowdown actually applied on a previous frame permits arrival.
        if arrived and not (self._result.permit and self._slow_limit is not None
                            and 0 < max(self.motor.pwm) <= self._slow_limit):
            route_ok = False
            arrived = None
        leg = self.leg
        event = Observation(leg.boot_id, leg.run_id, leg.mission_id, leg.drive_epoch,
                            o.frame_id, o.capture_ms, sample.path_ok is True,
                            sample.sensor_ok is True, collision.value, route_ok, arrived)
        blocked = (candidate if collision == Collision.BLOCKED and route_ok
                   and sample.path_ok is True else None)
        return event, collision, blocked

    def _limit(self, result):
        p, s = result.permit, result.status
        if p and s.loss_policy == "TO_CHECKPOINT" and self._slow_limit is not None:
            result = replace(result, permit=replace(p, max_pwm=min(self._slow_limit, p.max_pwm)))
        return result

    def _new_input_error(self, result):
        # Match 2B even in READY. 2A replays the same immutable Ack, whereas
        # a new schema error can have identical fields, including command_id.
        prior_rev = self.status.state_rev
        rejected = [a for a in result.acks if a.result == "REJECTED" and a.reason in _INPUT_ERRORS]
        fresh = any(a.state_rev >= prior_rev and self._rejections.get(id(a)) is not a
                    for a in rejected)
        if result.status.state_rev != prior_rev:
            self._rejections.clear()
        for a in rejected:
            if a.state_rev == result.status.state_rev:
                self._rejections[id(a)] = a
        return fresh or any(reason in _INPUT_ERRORS for reason in result.drops)

    def _invalid_handover(self, batch):
        # Handover consumes the remote permit before the usual output check.
        # Schema errors precede 2A cache lookup, so they can veto this transition
        # in the original batch. Do not supersede an operator's stop ID.
        s, permit = self.status, self._result.permit
        if (s.state != State.AUTO_ACTIVE or s.loss_policy != "TO_CHECKPOINT"
                or not permit or self._now >= permit.expires_ms
                or not any(isinstance(e, (Disconnected, Connected)) for e in batch)):
            return False
        malformed = False
        for event in batch:
            if isinstance(event, (Fault, Obstacle)):
                return False
            if isinstance(event, Message) and event.retained is False:
                error = validate(event.topic, event.payload)
                if not error and event.topic == "cmd/stop":
                    return False
                malformed |= error in _INPUT_ERRORS
        return malformed

    def _advance(self, batch):
        if self._invalid_handover(batch):
            batch.append(local_stop("INVALID_EDGE_INPUT"))

        first = self._fsm.step(self._now, *batch)
        malformed = self._new_input_error(first)
        if not malformed or (not first.permit and first.status.state != State.AUTO_LOCAL):
            return first
        # Include the first grant and the gap before a new local sample. Feed
        # only STOP back to 2A, never the original observations or stop replies.
        halted = self._fsm.step(self._now, local_stop("INVALID_EDGE_INPUT"))
        return replace(halted, acks=first.acks + halted.acks,
                       records=first.records + halted.records,
                       drops=first.drops + halted.drops, tick=halted.tick or first.tick)

    def step(self, now_ms: int, *events) -> Result:
        if not uint(now_ms) or now_ms < self._now:
            raise ValueError("expected monotonic AGV ms")
        self._now = now_ms
        self.decision = collision = blocked = None
        before = self.status
        batch = []
        samples = []
        for e in events:
            if isinstance(e, LocalFrame):
                samples.append(e)
            elif isinstance(e, Observation):
                # Raw 2A observations may serve ordinary FOLLOW_LINE only.
                # In particular a caller cannot supply CLEAR or claim arrival.
                if before.mission_id and before.loss_policy == "STOP":
                    batch.append(e)
                elif self._plan:
                    batch.append(Fault("UNBOUND_OBSERVATION"))
            else:
                batch.append(e)
        if self._plan and before.state == State.STOPPING:
            if now_ms >= self._end_ms and now_ms < self._result.stop.deadline_ms:
                batch.append(Fault("ARRIVAL_TIMEOUT"))
        elif self._plan and samples:
            if len(samples) != 1:
                batch.append(Fault("AMBIGUOUS_FRAME"))
            else:
                try:
                    obs, collision, blocked = self._observe(samples[0])
                    batch.append(obs)
                except (TypeError, ValueError, IndexError, AttributeError, OverflowError):
                    batch.append(Fault("INVALID_OBSERVATION"))
                    collision = Collision.UNKNOWN
        # 2A resolves hazards and STOP before loss, expiry before new grants,
        # and validates stop ID, session, tick, epoch and all mission limits.
        result = self._limit(self._advance(batch))
        self.output = self.motor.apply(now_ms, result)
        if blocked:
            o = samples[0].observations
            event = SegmentBlocked(
                f"{before.boot_id}:blocked:{before.drive_epoch}:{o.frame_id}", before.boot_id,
                before.run_id, before.environment_id, before.map_version, before.mission_id,
                result.status.state_rev, before.drive_epoch, "SEGMENT_BLOCKED", "OBSTACLE",
                now_ms, before.segment_id, self.leg.direction, self._plan.stop_id,
                o.frame_id, o.capture_ms, blocked)
            result = replace(result, records=result.records + (event,))
        if (collision is None and before.loss_policy == "TO_CHECKPOINT"
                and self._last_capture > self._since and now_ms - self._last_capture >= 200):
            collision = Collision.STALE
        if collision is not None and collision != Collision.CLEAR:
            result = replace(result, status=replace(result.status, collision_state=collision.value))
        self._sync_plan(result, events)
        self._result = result
        return result
