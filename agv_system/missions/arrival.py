"""Single directed leg. All distances below are synthetic image rows, never metres."""

from dataclasses import dataclass

from agv_system.areas import Observations


@dataclass(frozen=True, kw_only=True)
class Leg:
    boot_id: str
    run_id: str
    mission_id: str
    drive_epoch: int
    environment_id: str
    map_version: str | None
    segment_id: str
    direction: str


@dataclass(frozen=True)
class MoveToArea:
    leg: Leg
    area_id: str
    stop_id: str
    max_pwm: float
    timeout_ms: int

    def __post_init__(self):
        leg = self.leg
        ids = (leg.boot_id, leg.run_id, leg.mission_id, leg.environment_id,
               leg.segment_id, self.area_id, self.stop_id)
        if leg.map_version is not None:
            ids += (leg.map_version,)
        if (not all(isinstance(v, str) and v.strip() for v in ids)
                or type(leg.drive_epoch) is not int or leg.drive_epoch < 0
                or leg.direction not in ("forward", "reverse")
                or type(self.timeout_ms) is not int or self.timeout_ms <= 0
                or type(self.max_pwm) not in (float, int) or not 0 < self.max_pwm <= 1):
            raise ValueError("invalid MOVE_TO_AREA")


@dataclass(frozen=True)
class StopMatch:
    """Independent association with a pair of components in this frame only."""
    area_id: str
    stop_id: str
    support_components: tuple[int, int]


@dataclass(frozen=True)
class RouteFix:
    """Trusted localization input, including direction and absence of unplanned forks."""
    leg: Leg
    frame_id: int
    capture_ms: int
    single_line_confirmed: bool
    matches: tuple[StopMatch, ...] = ()

    def error(self, leg, frame, now_ms):
        if not isinstance(self.leg, Leg) or type(self.leg.drive_epoch) is not int:
            return "ROUTE_MISMATCH"
        if self.leg.direction != leg.direction:
            return "WRONG_DIRECTION"
        if self.leg != leg or frame.boot_id != leg.boot_id:
            return "ROUTE_MISMATCH"
        if self.single_line_confirmed is not True or not isinstance(self.matches, tuple):
            return "ROUTE_UNCERTAIN"
        if (type(self.frame_id) is not int or self.frame_id < 0
                or type(self.capture_ms) is not int or self.capture_ms < 0
                or (self.frame_id, self.capture_ms) != (frame.frame_id, frame.capture_ms)
                or not 0 <= now_ms - self.capture_ms < 200):
            return "STALE_FIX"


@dataclass(frozen=True)
class Decision:
    phase: str
    reason: str
    max_pwm: float


class StopTracker:
    """One-shot per mission. REQUEST_STOP requires a separate output barrier."""

    def __init__(self, plan: MoveToArea, started_ms: int):
        self.plan = plan
        self.deadline_ms = started_ms + plan.timeout_ms
        self._frame = -1
        self._capture = self._now = started_ms
        self._track = self._previous_y = self._terminal = None
        self._hits = 0
        self._slow = False

    def _finish(self, reason):
        phase = "REQUEST_STOP" if reason == "STOP_WINDOW" else "ABORT"
        self._terminal = Decision(phase, reason, 0.)
        return self._terminal

    def update(self, now_ms: int, observation: Observations, fix: RouteFix | None) -> Decision:
        if self._terminal:
            return self._terminal
        o = observation
        if now_ms >= self.deadline_ms:
            return self._finish("STOP_MISSING" if not self._hits else "APPROACH_TIMEOUT")
        if (now_ms < self._now or o.frame_id <= self._frame or o.capture_ms <= self._capture
                or self._frame >= 0 and o.capture_ms - self._capture >= 200):
            return self._finish("STALE_FRAME")
        self._now, self._frame, self._capture = now_ms, o.frame_id, o.capture_ms
        if not isinstance(fix, RouteFix):
            return self._finish("NO_FIX")
        error = fix.error(self.plan.leg, o, now_ms)
        if error:
            return self._finish(error)
        if o.stop_evidence in ("path_frame_mismatch", "path_invalid"):
            return self._finish("PATH_UNCERTAIN")
        if any(a.color is None for a in o.areas):
            return self._finish("AMBIGUOUS_AREA")
        if not o.stops:
            if self._hits or fix.matches:
                return self._finish("STOP_LOST")
            if sum(a.stable for a in o.areas) >= 2:
                return self._finish("STOP_UNCERTAIN")
            return Decision("APPROACH", "SEARCH", self.plan.max_pwm)
        if (len(o.stops) != 1 or len(fix.matches) != 1 or o.stop_evidence != "observed"
                or o.line_source not in ("local_ink", "selected_path")):
            return self._finish("AMBIGUOUS_STOP")
        point = o.stops[0]
        expected = StopMatch(self.plan.area_id, self.plan.stop_id, point.support_components)
        if fix.matches[0] != expected:
            return self._finish("STOP_MISMATCH")
        key = (point.support_tracks, point.color, o.line_source)
        if (not .65 <= point.confidence <= 1 or len(set(point.support_tracks)) != 2
                or self._track is not None and key != self._track):
            return self._finish("STOP_UNCERTAIN")
        y = point.center_px[1]
        if point.motion == "passing" or y >= 165:
            return self._finish("OVERSHOOT")
        if (point.motion == "receding"
                or self._previous_y is not None and y < self._previous_y - 1):
            return self._finish("RECEDING")
        self._previous_y, self._track = y, key
        self._hits += 1
        approaching = point.motion == "approaching" and self._hits >= 3
        if self._hits >= 3 and not approaching:
            return self._finish("APPROACH_UNCERTAIN")
        if y >= 140:
            return self._finish("STOP_WINDOW" if self._slow else "TOO_LATE")
        if approaching:
            self._slow = True
        if self._slow:
            return Decision("SLOW", "APPROACHING", self.plan.max_pwm * .5)
        return Decision("APPROACH", "TRACKING", self.plan.max_pwm)
