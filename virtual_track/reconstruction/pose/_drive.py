"""Event-time PWM prior, in W and radians. No hardware or control imports."""

import json
import math
from typing import NamedTuple

from .._profile import CAMERA_CONFIG
from ...field_drive import configured_drive, high_weight, targets


_DRIVE = configured_drive(
    json.loads(CAMERA_CONFIG.read_bytes()), "field"
)
_MAX_AGE_S = 1.0
_STARTUP_S = 0.16
ZERO = (0.0, 0.0, 0.0)


class Travel(NamedTuple):
    """Unsigned path totals, independent of the composed body transform."""

    distance_W: float = 0.0
    turn_rad: float = 0.0


def finite(value):
    return type(value) in (float, int) and math.isfinite(value)


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def compose(pose, step):
    x, y, yaw = pose
    dx, dy, da = step
    c, s = math.cos(yaw), math.sin(yaw)
    return x + c * dx - s * dy, y + s * dx + c * dy, wrap(yaw + da)


def _command(event):
    if event["action"] in ("stop_returned", "already_stopped"):
        return (0.0, 0.0)
    pwm = event.get("left_pwm"), event.get("right_pwm")
    if all(finite(v) and abs(v) <= 1 for v in pwm):
        return pwm
    return None


def _integrate(speed, omega, pwm, seconds):
    """drive_model.integrate field branch, retaining body velocity in W/s, rad/s.

    Share targets with the simulator without changing sys.path for its script
    imports. Start each segment in its own body frame, including pivot motion.
    """
    field = _DRIVE["field"]
    side = _DRIVE["map_side_m"]
    goal, turn, turn_tau = targets(*pwm, _DRIVE)
    goal /= side
    braking = abs(goal) < abs(speed) or goal * speed < 0
    tau = field["brake_tau_s" if braking else "accel_tau_s"]
    if min(pwm) < -_DRIVE["motor_deadband"]:
        tau = _DRIVE["time_constant_s"]
    high = field["high_forward"]
    pivot = high_weight(*pwm, high) * high["pivot_offset_W"]
    n = math.ceil(seconds / 0.01)
    dt = seconds / n
    linear = -math.expm1(-dt / tau) if tau else 1.0
    angular = -math.expm1(-dt / turn_tau) if turn_tau else 1.0
    step = ZERO
    distance = turn_total = 0.0
    for _ in range(n):
        speed += linear * (goal - speed)
        omega += angular * (turn - omega)
        a = omega * dt
        # Sum before composition. A reversal can occur even within one
        # command as velocity decays through zero. The pivot adds lateral
        # velocity, so use the body center's arc length, not its chord.
        distance += math.hypot(speed * dt, pivot * a)
        turn_total += abs(a)
        # Circular arc in the local frame, stable even for tiny yaw rates.
        half = a * 0.5
        length = speed * dt * (math.sin(half) / half if half else 1.0)
        dx = length * math.cos(half) - 2 * pivot * math.sin(half)**2
        dy = length * math.sin(half) + pivot * math.sin(a)
        step = compose(step, (dx, dy, a))
    return step, speed, omega, Travel(distance, turn_total)


class MotorTimeline:
    """Keep one pending timestamp. Only consume reports through the capture."""

    def __init__(self, motors):
        self.events = iter(motors)
        self.pending = None
        self.time = self.returned = self.origin = None
        self.pwm = None
        self.speed = self.omega = 0.0

    def advance(self, now, key, *, gap_rate=None):
        """Return net step, relative support and travel since the last capture.

        A gap invalidates the interval. A zero-support step is for internal
        propagation only. Use gap_rate just for uncovered time, or hold still
        there during startup. Travel survives even if propagation is impossible.
        """
        if self.origin is None:
            self.origin = now
        start = self.time
        step = ZERO
        distance = turn = 0.0
        quality = 1.0
        while True:
            if self.pending is None:
                self.pending = next(self.events, None)
            event = self.pending
            stamp = event.get("mono_s") if event is not None else None
            if event is not None and not finite(stamp):
                self.pending = None
                continue
            due = event is not None and stamp <= now
            if due:
                if event.get("session_key", key) != key:
                    raise ValueError("motor and frame sessions differ")
                if event.get("action") not in ("set_motors_returned", "stop_returned", "already_stopped"):
                    self.pending = None
                    continue
            end = stamp if due else now
            if self.time is not None and end < self.time:
                raise ValueError("motor reports must be ordered by mono_s")
            if self.time is not None and end > self.time:
                covered_end = self.time
                if self.pwm is None:
                    # First capture can precede the startup stop acknowledgement.
                    if self.returned is None and end <= self.origin + _STARTUP_S and due:
                        covered_end = end
                        quality = min(quality, 0.45)
                else:
                    # Preserve the valid prefix even when the next report or
                    # capture lands beyond expiry. Never run the old PWM past it.
                    covered_end = min(end, self.returned + _MAX_AGE_S)
                if self.pwm is not None and covered_end > self.time:
                    delta, self.speed, self.omega, travel = _integrate(
                        self.speed, self.omega, self.pwm, covered_end - self.time
                    )
                    step = compose(step, delta)
                    distance += travel.distance_W
                    turn += travel.turn_rad
                    age = min(covered_end - self.returned, _MAX_AGE_S)
                    if age > 0.2:
                        quality = min(quality, 0.2 / age)
                    if min(self.pwm) < 0:
                        quality = min(quality, 0.55)  # nominal reverse dynamics
                if covered_end < end:
                    quality = 0.0
                    self.pwm = None
                    self.speed = self.omega = 0.0
                    if gap_rate is not None:
                        gap = tuple(v * (end - covered_end) for v in gap_rate)
                        step = compose(step, gap)
                        distance += math.hypot(*gap[:2])
                        turn += abs(gap[2])
            self.time = end
            if not due:
                break
            self.pending = None
            self.pwm = _command(event)
            self.returned = stamp
            if self.pwm is None:
                self.speed = self.omega = quality = 0.0
        if start is None:
            # Retain warm-up velocity, discard all pre-origin displacement.
            return ZERO, 1.0, Travel()
        if not quality or self.pwm is None:
            # Without a rate, step already composes the signed motion on
            # both sides of a gap with identity for the gap itself. Only
            # startup permits this assumption, measured from the first frame.
            if gap_rate is None and now > self.origin + _STARTUP_S:
                step = None
            return step, 0.0, Travel(distance, turn)
        return step, quality, Travel(distance, turn)
