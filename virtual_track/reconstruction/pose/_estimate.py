"""Causal pose accumulation, independent of the replay file format."""

import math

from ..geometry import estimate_pair
from ._drive import MotorTimeline, Travel, ZERO, _STARTUP_S, compose, finite
from ._landmarks import Landmarks


_MAX_GAP_S = 0.60
_MAX_RISK = 1.5
_METHODS = ("pwm", "flow", "fused", "landmark")


class _Gap:
    """Bound propagation without reliable observations, including PWM-only bridges."""

    def __init__(self):
        self.seconds = self.distance = self.turn = 0.0
        self.covered = True

    def expired(self, dt, travel, reliable, motor_support):
        if reliable:
            self.seconds = self.distance = self.turn = 0.0
            self.covered = True
            return False
        self.covered &= motor_support
        self.seconds += dt
        self.distance += travel.distance_W
        self.turn += travel.turn_rad
        return (self.seconds > (1.25 if self.covered else _MAX_GAP_S)
                or self.distance > 0.08 or self.turn > 0.35)


def _flow(prev, curr, dt):
    if not (prev["valid"] and curr["valid"]):
        return None, 0.0, "invalid_image"
    first, last = prev["frame_id"], curr["frame_id"]
    if type(first) is not int or last != first + 1:
        return None, 0.0, "frame_gap"
    pair = estimate_pair(prev["bgr"], curr["bgr"], dt)
    if not pair["valid"]:
        return None, 0.0, pair["reason"]
    step = pair["dx_W"], pair["dy_W"], pair["dyaw_rad"]
    if (not all(map(finite, step)) or math.hypot(*step[:2]) > 0.4 * dt + 0.002
            or abs(step[2]) > 3 * dt + 0.02):
        return None, 0.0, "implausible_flow"
    residual = pair["residual_px"]
    if not finite(residual) or residual < 0 or pair["inliers"] < 8:
        return None, 0.0, "poor_flow"
    support = 0.45 + 0.55 * min(1.0, pair["inliers"] / 50)
    quality = support / (1 + (residual / 0.95)**2)
    return step, quality, "ok"


def _blend(pwm, prior, flow, quality, dt):
    # Both are increments in the previous body frame. Discount contradictory
    # visual steps, especially on short intervals with noisy yaw estimates.
    difference = tuple(b - a for a, b in zip(pwm, flow))
    mismatch = math.hypot(math.hypot(*difference[:2]) / (0.002 + 0.08 * dt),
                          difference[2] / (0.02 + 0.6 * dt))
    agreement = 1 / max(1.0, mismatch)
    weight = quality * agreement / (quality * agreement + 1.1 * prior)
    step = tuple(a + weight * d for a, d in zip(pwm, difference))
    support = (0.45 * prior + 0.55 * quality) * agreement
    return step, support, weight


def _row(frame, pose, confidence, source, reason, **details):
    x, y, yaw = pose if pose is not None else (None, None, None)
    return dict(session_key=frame["session_key"], frame_id=frame["frame_id"],
                capture_mono_s=frame["capture_mono_s"], x_W=x, y_W=y, yaw_rad=yaw,
                confidence=confidence, valid=pose is not None, source=source,
                reason=reason, **details)


def estimate_poses(frames, motors, method):
    """Yield one dict per 1A frame of one session, in capture order.

    The first body frame is the origin. Motors must be in return-time order
    (unused for flow). After loss, a new call is needed for a new origin.
    """
    if method not in _METHODS:
        raise ValueError(f"method must be one of {_METHODS}")
    drive = None if method == "flow" else MotorTimeline(motors)
    markers = Landmarks() if method == "landmark" else None
    previous = None
    pose = ZERO
    risk = 0.0
    outage = _Gap()
    lost = None
    last_rate = None
    last_image = None
    for frame in frames:
        now, key = frame["capture_mono_s"], frame["session_key"]
        if previous is not None and previous["session_key"] != key:
            raise ValueError("one session per estimate_poses call")
        if not finite(now):
            if previous is None:
                lost = "missing_origin_time"
            yield _row(frame, None, 0.0, "unknown", "missing_time")
            continue
        if lost:
            yield _row(frame, None, 0.0, "unknown", lost)
            continue
        if previous is None:
            origin = now
            last_image = now
            if drive is not None:
                drive.advance(now, key)
            previous = frame
            yield _row(frame, pose, 1.0 if frame["valid"] else 0.4, "origin", "origin")
            continue
        dt = now - previous["capture_mono_s"]
        if dt <= 0:
            yield _row(frame, None, 0.0, "unknown", "non_increasing_time")
            continue
        image_gap = now - last_image
        if dt > _MAX_GAP_S or image_gap > _MAX_GAP_S:
            lost = "capture_gap" if dt > _MAX_GAP_S else "image_timeout"
            yield _row(frame, None, 0.0, "unknown", lost)
            continue
        if frame["valid"] and (method == "pwm" or frame["bgr"] is not None):
            last_image = now
            image_gap = 0.0

        flow, quality, reason = (None, 0.0, "ok")
        if method != "pwm":
            flow, quality, reason = _flow(previous, frame, dt)
        pwm, prior, motor_travel = None, 0.0, Travel()
        if drive is not None:
            pwm, prior, motor_travel = drive.advance(
                now, key, gap_rate=last_rate if flow is None else None
            )
        gap = type(frame["frame_id"]) is not int or previous["frame_id"] != frame["frame_id"] - 1
        previous = frame

        weight = None
        if method == "pwm":
            step, support, source = pwm, 0.65 * prior, "pwm"
            if prior < 1:
                reason = "weak_pwm"
        elif flow is not None and prior > 0:
            # A zero-support partial PWM step cannot refine whole-pair flow.
            step, support, weight = _blend(pwm, prior, flow, quality, dt)
            source = "fused"
        elif flow is not None:
            step, support, source = flow, 0.85 * quality, "flow"
            if drive is not None:
                reason = "missing_pwm"
        else:
            step, support, source = pwm, 0.4 * prior, "pwm"

        if gap or image_gap or dt > 0.16:
            support *= 0.5
            if reason == "ok":
                reason = "frame_gap"
        reliable = prior >= 0.2 if method == "pwm" else quality >= 0.2 and support >= 0.15
        if flow is None and not prior:
            source = "unknown"
            if drive is not None:
                reason = "awaiting_motion" if last_rate is None else "missing_motion"
            elif last_rate is not None:
                step = tuple(v * dt for v in last_rate)

        # With a timeline, the no-flow step already includes any uncovered
        # subintervals once. Flow instead spans the entire capture interval.
        if drive is not None and flow is None:
            travel = motor_travel
        else:
            travel = Travel(math.hypot(*step[:2]), abs(step[2])) if step is not None else Travel()
            if not reliable:
                travel = Travel(max(travel.distance_W, motor_travel.distance_W),
                                max(travel.turn_rad, motor_travel.turn_rad))

        # Count every weak interval, including initial waits without a rate.
        if outage.expired(dt, travel, reliable, prior >= 0.5):
            lost = "pwm_timeout" if method == "pwm" else "flow_timeout"
            yield _row(frame, None, 0.0, "unknown", lost, blind_s=outage.seconds)
            continue
        if step is None:
            if now > origin + _STARTUP_S:
                lost = "no_motion_prior"
            yield _row(frame, None, 0.0, "unknown", lost or "awaiting_motion",
                       blind_s=outage.seconds)
            continue
        if reliable:
            last_rate = tuple(d / dt for d in step)
        pose = compose(pose, step)
        risk += (0.04 * travel.distance_W + 0.012 * travel.turn_rad
                 + (0.006 if reliable else 0.04) * dt * (1 - support))
        if risk > _MAX_RISK:
            lost = "drift_limit"
            yield _row(frame, None, 0.0, "unknown", lost)
            continue
        if source == "unknown":
            yield _row(frame, None, 0.0, source, reason, blind_s=outage.seconds)
            continue

        details = dict(flow_quality=quality, flow_weight=weight, pwm_quality=prior,
                       blind_s=outage.seconds)
        if markers is not None:
            forward = reliable and not gap and flow is not None and flow[0] > 0
            pose, evidence = markers.observe(frame, pose, step, forward)
            details["landmark"] = evidence
            if evidence["decision"] == "corrected":
                source = "landmark"
                risk *= 0.75
        confidence = support * math.exp(-risk - outage.seconds / _MAX_GAP_S)
        yield _row(frame, pose, confidence, source, reason, **details)
