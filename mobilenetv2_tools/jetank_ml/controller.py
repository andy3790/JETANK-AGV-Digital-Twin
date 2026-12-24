"""One candidate selector; no hardware imports and no unseen arbitrary turn."""
import math
import numpy as np

from .common import action_conditioned, candidate_names, output_shapes, digest, pixel_waypoints
from .paths import arc, curvatures
from .preprocess import probabilities


def stop(reason, **extra):
    return dict({"action": "stop", "reason": reason, "speed_mps": 0.0, "yaw_rate_rps": 0.0, "left_pwm": 0.0, "right_pwm": 0.0}, **extra)


class MotionSupervisor:
    """Bound pivot recovery using ego odometry, never scene/route truth.

    Pauses or tiny forward commands do not replenish the pivot budget. A new
    budget requires measured forward travel; a clear rotation is not a goal.
    """
    def __init__(self, spec):
        self.policy = spec["motion"]["supervision"]
        self.braking_tau_s = spec["motion"]["time_constant_s"]
        self.pivot_time = self.pivot_angle = self.forward_progress = 0.
        self.pivot_sign = 0
        self.blocked_reason = None
        self.last_yaw_rate = 0.

    def filter(self, command):
        if command["action"] == "stop" or command["speed_mps"] != 0:
            return command
        sign = 1 if command["yaw_rate_rps"] > 0 else -1
        if self.pivot_sign and sign != self.pivot_sign:
            self.blocked_reason = "pivot_direction_reversal_without_progress"
        if self.pivot_time + command["execute_s"] > self.policy["max_pivot_seconds"] + 1e-8:
            self.blocked_reason = "pivot_time_budget_exhausted"
        current_yaw = command["motion"][4] if command.get("motion") else self.last_yaw_rate
        # Reserve the nominal braking rotation as well as the next command.
        angular_bound = max(abs(current_yaw), abs(command["yaw_rate_rps"]))*(command["execute_s"] + self.braking_tau_s)
        if self.pivot_angle + angular_bound > self.policy["max_pivot_angle_rad"] + 1e-8:
            self.blocked_reason = "pivot_angle_budget_exhausted"
        if self.blocked_reason:
            return stop(self.blocked_reason, recovery_required=True,
                        pivot_seconds=self.pivot_time, pivot_angle_rad=self.pivot_angle)
        self.pivot_sign = sign
        self.forward_progress = 0.
        return command

    def observe(self, command, speed, yaw_rate, dt):
        if not all(math.isfinite(v) for v in (speed, yaw_rate, dt)) or dt <= 0:
            self.blocked_reason = "invalid_ego_motion_observation"
            return
        self.last_yaw_rate = yaw_rate
        if self.pivot_sign and command["speed_mps"] == 0:
            self.pivot_angle += abs(yaw_rate)*dt
        if command["action"] != "stop" and command["speed_mps"] == 0:
            self.pivot_time += dt
        elif command["action"] != "stop" and command["speed_mps"] > 0:
            self.forward_progress += max(0., speed)*dt
            if self.forward_progress >= self.policy["reset_after_forward_m"]:
                self.pivot_time = self.pivot_angle = self.forward_progress = 0.
                self.pivot_sign = 0
                self.blocked_reason = None


def validate_drive(calibration, spec, model_hash=None):
    if calibration.get("status") != "measured" or calibration.get("camera_calibration_status") != "measured" or calibration.get("thresholds_validated") is not True:
        raise ValueError("Measured drive/camera calibration and validated thresholds are required")
    if calibration["contract_hash"] != digest(spec) or (model_hash is not None and calibration.get("model_hash") != model_hash):
        raise ValueError("Drive calibration does not match this model/contract")
    if action_conditioned(spec):
        raise ValueError("v6 real motor access requires a measured ego-state provider, bidirectional track/braking calibration and side/rear clearance validation; simulation and no-motor inference only")
    for key in ("measured_latency_p99_s", "actuator_response_s", "max_frame_age_s", "max_speed_mps", "curve_speed_mps", "recovery_speed_mps", "effective_track_spacing_m", "trusted_horizon_m", "distance_margin_m", "recovery_lateral_m"):
        val = calibration.get(key)
        if not isinstance(val, (int, float)) or not math.isfinite(val) or val <= 0:
            raise ValueError("Missing positive measured/configured drive value: " + key)
    for key in ("braking_table", "left_speed_pwm", "right_speed_pwm"):
        table = np.asarray(calibration.get(key), float)
        if table.ndim != 2 or table.shape[1] != 2 or len(table) < 2 or not np.isfinite(table).all():
            raise ValueError("Expected measured [speed, value] table: " + key)
        if not np.all(np.diff(table[:, 0]) > 0) or not np.all(np.diff(table[:, 1]) >= 0) or not np.array_equal(table[0], [0, 0]):
            raise ValueError("Tables must start at [0,0] and increase monotonically; forward-only controller")
        if key != "braking_table" and (table[-1, 1] > 1 or table[-1, 1] <= 0):
            raise ValueError("PWM values must be in [0,1]")
    if pixel_waypoints(spec):
        value = calibration.get("recovery_lateral_px")
        if not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 < value < 112:
            raise ValueError("Pixel policy requires validated recovery_lateral_px")
    return True


def select_candidate(outputs, spec, motions=None, max_speed=None, allowed=None, *, yaw_target=None):
    """Image predictions only; shared by hardware and simulation controllers."""
    if len(outputs) != 4 or any(not np.isfinite(v).all() for v in outputs):
        return stop("non_finite_prediction")
    expected = output_shapes(spec)
    if any(tuple(np.asarray(v).shape) != shape for v, shape in zip(outputs, expected)):
        return stop("invalid_output_shape")
    collision, xy, visibility, road = probabilities(outputs)
    thresholds = spec["thresholds"]
    if road[0, 0] < thresholds["road_visible_min"]:
        return stop("road_not_visible_search_required")
    is_pixel = pixel_waypoints(spec)
    valid = visibility[0] >= thresholds["waypoint_visible_min"]
    if not is_pixel:
        valid &= xy[0, :, 0] > 0.02
    if not valid.any():
        return stop("no_observable_forward_waypoint")
    points = xy[0, valid]
    # No automatic forward U-turn/reverse for a target behind the camera.
    if is_pixel:
        if np.any((points < 0) | (points >= 224)) or np.any(abs(points[:, 1] - np.asarray(spec["waypoint_rows_px"])[valid]) > .01):
            return stop("implausible_pixel_waypoints")
    elif np.any(np.linalg.norm(points, axis=1) > 2 * spec["waypoint_distances_m"][-1]):
        return stop("implausible_waypoints")
    free = (collision[0, :, 0] >= thresholds["clear_min"]) & (collision[0, :, 1] <= thresholds["blocked_max"]) & (collision[0, :, 2] <= thresholds["unknown_max"])
    if action_conditioned(spec):
        return select_motion(collision[0], points, valid, free, spec, motions, max_speed, allowed, yaw_target=yaw_target)
    if not free.any():
        return stop("no_observable_clear_candidate")
    if is_pixel:
        policy = spec["pixel_control"]
        weights = np.asarray(policy["point_weights"])[valid]
        offset = float(np.average((points[:, 0] - 112.) / 112., weights=weights))
        step = 2 * policy["turn_threshold_normalized"]
        # Image u grows rightward; positive body curvature turns left.
        scores = [abs(offset - desired) if free[d] else float("inf")
                  for d, desired in enumerate((-step, 0., step))]
        direction = min((1, 0, 2), key=lambda d: scores[d])
        return {"action": spec["directions"][direction], "curvature_per_m": curvatures(spec)[direction],
                "near_lateral_px": float(points[0, 0] - 112.), "image_offset_normalized": offset}
    scores = []
    for d, k in enumerate(curvatures(spec)):
        if not free[d]:
            scores.append(float("inf"))
            continue
        # Compare only the three labelled arcs. No interpolated curvature after selection.
        distances = np.minimum(np.linalg.norm(points, axis=1), spec["paths"]["distance_m"])
        path_points = arc(k, distances)[:, :2]
        scores.append(float(np.mean(np.linalg.norm(path_points - points, axis=1))))
    # Straight first on ties; never introduce an unconditional left preference.
    direction = min((1, 0, 2), key=lambda d: scores[d])
    chosen = spec["directions"][direction]
    k = curvatures(spec)[direction]
    near = points[np.argmin(np.linalg.norm(points, axis=1))]
    return {"action": chosen, "curvature_per_m": k, "near_lateral_m": float(near[1])}


def select_motion(probabilities, points, valid, free, spec, motions, max_speed=None, allowed=None, *, yaw_target=None):
    from .motion import validate as validate_motions
    try:
        a = validate_motions(np.asarray(motions)[None], spec, batch=1)[0]
    except (ValueError, TypeError):
        return stop("invalid_motion_input")
    if max_speed is not None:
        if not math.isfinite(max_speed) or max_speed <= 0:
            return stop("invalid_speed_limit")
        # Filter commands before choosing; never change a scored trajectory.
        free &= a[:, 0] <= max_speed + 1e-6
    if allowed is not None:
        if np.asarray(allowed).shape != free.shape:
            return stop("invalid_motion_mask")
        free &= np.asarray(allowed, bool)
    policy = spec["motion"]
    weights = np.asarray(spec["pixel_control"]["point_weights"])[valid]
    offset = float(np.average((points[:,0]-112.)/112., weights=weights))
    desired = -policy["steering_gain_rps"]*offset
    if yaw_target is not None:
        try:
            desired = yaw_target(points, weights)
        except ValueError:
            return stop("invalid_ground_waypoint")
        if not math.isfinite(desired):
            return stop("invalid_ground_waypoint")
    # A frontal image cannot establish a blind search direction when the road
    # is lost (handled above). Pivot only toward a sufficiently displaced road.
    pivot = a[:,0] == 0
    free &= ~pivot | ((abs(offset) >= policy["pivot_min_offset"]) & (a[:,1]*desired > 0))
    if not free.any():
        return stop("no_observable_clear_candidate")
    w = policy["score_weights"]
    score = (w["heading"]*abs(a[:,1]-desired)/policy["normalization"][1]
             - w["progress"]*a[:,0]/policy["normalization"][0]
             + w["smoothness"]*(abs(a[:,0]-a[:,3])/policy["normalization"][0]
                                + abs(a[:,1]-a[:,4])/policy["normalization"][1])
             + w["risk"]*(probabilities[:,1]+probabilities[:,2]))
    eligible = np.flatnonzero(free)
    i = min(eligible, key=lambda j: (score[j], abs(a[j,1]), -a[j,0], int(j)))
    v, omega, seconds = map(float, a[i,:3])
    return {"action": candidate_names(spec)[i], "candidate_index": int(i),
            "reason": "visible_road_motion_selection", "speed_mps": v, "yaw_rate_rps": omega,
            "horizon_s": seconds, "execute_s": policy["control_period_s"],
            "curvature_per_m": omega/v if v else None, "near_lateral_px": float(points[0,0]-112.),
            "image_offset_normalized": offset, "motion": a[i].tolist()}


def choose(outputs, spec, calibration, frame_age_s, model_hash=None, motions=None):
    if not math.isfinite(frame_age_s) or frame_age_s < 0 or frame_age_s > calibration.get("max_frame_age_s", 0.2):
        return stop("stale_frame")
    selected = select_candidate(outputs, spec, motions)
    if selected["action"] == "stop":
        return selected
    if action_conditioned(spec):
        return stop("action_motion_hardware_calibration_required", suggested_candidate=selected["action"])
    chosen, k = selected["action"], selected["curvature_per_m"]
    direction = spec["directions"].index(chosen)
    try:
        validate_drive(calibration, spec, model_hash)
    except (ValueError, KeyError, TypeError) as exc:
        return stop("drive_calibration_required", suggested_candidate=chosen, detail=str(exc))
    unit = "px" if pixel_waypoints(spec) else "m"
    recovering = abs(selected["near_lateral_" + unit]) > calibration["recovery_lateral_" + unit]
    cap = calibration["max_speed_mps"]
    if direction != 1:
        cap = min(cap, calibration["curve_speed_mps"])
    if recovering:
        cap = min(cap, calibration["recovery_speed_mps"])
    spacing = calibration["effective_track_spacing_m"]
    factors = (1 - k * spacing / 2, 1 + k * spacing / 2)
    if min(factors) <= 0:
        return stop("candidate_requires_unmeasured_reverse_track_motion")
    for factor, key in zip(factors, ("left_speed_pwm", "right_speed_pwm")):
        cap = min(cap, calibration[key][-1][0] / factor)
    latency = max(frame_age_s, calibration["measured_latency_p99_s"]) + calibration["actuator_response_s"]
    horizon = min(calibration["trusted_horizon_m"], spec["paths"]["distance_m"])
    brake = np.asarray(calibration["braking_table"], float)
    cap = min(cap, brake[-1, 0])
    # Upper-bin braking distances, not optimistic interpolation or extrapolation.
    candidates = sorted(set([cap] + brake[brake[:, 0] <= cap, 0].tolist()), reverse=True)
    speed = 0.0
    used_braking_distance = 0.0
    for v in candidates:
        idx = min(int(np.searchsorted(brake[:, 0], v)), len(brake) - 1)
        stopping = float(brake[idx, 1])
        if v * latency + stopping + calibration["distance_margin_m"] <= horizon:
            speed, used_braking_distance = v, stopping
            break
    if speed <= 0:
        return stop("stopping_distance_exceeds_trusted_horizon")
    pwms = []
    for factor, key in zip(factors, ("left_speed_pwm", "right_speed_pwm")):
        table = np.asarray(calibration[key], float)
        pwms.append(float(np.interp(speed * factor, table[:, 0], table[:, 1])))
    return {"action": chosen, "reason": "visible_road_recovery" if recovering else "visible_road_tracking", "speed_mps": speed,
            "curvature_per_m": k, "yaw_rate_rps": speed * k, "left_pwm": pwms[0], "right_pwm": pwms[1],
            "stopping_budget_m": speed * latency + used_braking_distance + calibration["distance_margin_m"], "trusted_horizon_m": horizon}
