"""4C adapter only. Synthetic 5A observations, route fixes, ego and V6 states."""

from agv_system.areas import Observations, StopCandidate
from agv_system.control import Fault, Observation, State
from agv_system.control.protocol import uint
from agv_system.missions import RouteFix, StopMatch

from .drive import LocalFrame, SafetyDrive, VirtualProfile
from .passage import Passage


def verified(segment, boot_id="B"):
    return VirtualProfile(boot_id=boot_id, segment=segment, area_id="orange", direction="forward",
                          field_stop_checked=True, camera_checked=True, route_checked=True,
                          checkpoint_checked=True, sensor_checked=True, ego_checked=True,
                          braking_checked=True)


def detection(leg, frame, capture, *, y=None, stop="Y", confirmed=True):
    stops = matches = ()
    if y is not None:
        stops = (StopCandidate("orange", (112, y), (y-8, y+8), (1, 2), (3, 4),
                               .75, "approaching"),)
        matches = (StopMatch("orange", stop, (1, 2)),)
    obs = Observations(leg.boot_id, frame, capture, (), stops,
                       "observed" if stops else "no_supported_point", "local_ink")
    return obs, RouteFix(leg, frame, capture, confirmed, matches)


class AcceptanceDrive:
    def __init__(self, segment):
        self.drive = SafetyDrive("B", mock_max_pwm=.35, profile=verified(segment))
        self._local_since = None

    def _sample(self, e):
        leg = self.drive.leg
        if (not leg or not uint(e.drive_epoch) or (e.boot_id, e.run_id, e.mission_id, e.drive_epoch) !=
                (leg.boot_id, leg.run_id, leg.mission_id, leg.drive_epoch)):
            return e
        if not uint(e.frame_id) or not uint(e.capture_ms):
            return Fault("INVALID_OBSERVATION")
        prior = None
        y = None
        if self._local_since is not None:
            # 4C provides one aggregate lane/collision sample every 50 ms.
            # Simulate a separate stop camera's first sighting at +25 ms.
            # It supplies no collision, lane, permit or additional PWM.
            elapsed = e.capture_ms - self._local_since
            if elapsed == 50:
                prior = detection(leg, e.frame_id-1, self._local_since+25, y=78)
            y = 80 + elapsed // 10
        if e.arrived_checkpoint_id is not None:
            y = 145
        obs, fix = detection(leg, e.frame_id, e.capture_ms, y=y,
                             stop="Y" if e.arrived_checkpoint_id is None else e.arrived_checkpoint_id,
                             confirmed=e.segment_confirmed)
        passage = None
        if e.collision_state != "NOT_AVAILABLE":
            state = {"CLEAR": "clear", "BLOCKED": "blocked"}.get(str(e.collision_state), "unknown")
            capture = e.capture_ms - 200 if e.collision_state == "STALE" else e.capture_ms
            passage = Passage(leg, e.frame_id, capture, .08, 0., (state,)*16)
        return LocalFrame(obs, fix, passage, e.path_ok, e.sensor_ok, prior)

    def step(self, now_ms, *events):
        result = self.drive.step(now_ms, *(self._sample(e) if isinstance(e, Observation) else e
                                           for e in events))
        if result.status.state == State.AUTO_LOCAL and self._local_since is None:
            self._local_since = now_ms
        return result


def factory(segment):
    return AcceptanceDrive(segment)
