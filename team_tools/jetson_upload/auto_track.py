"""Direction-free camera policy. Inference receives one camera frame and time, never a map pose."""
import math
import threading
import numpy as np
import cv2

ROWS = np.arange(216, 35, -10)
MAX_AGE = .20


def image_stripe(bgr):
    # Relative darkness needs support on both sides. Uniform floors and shadow interiors have no response.
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    smooth = cv2.GaussianBlur(gray, (3, 3), 0)
    background = cv2.morphologyEx(smooth, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (45, 45)))
    return cv2.subtract(background, smooth)


def trace_stripe(bgr, probabilities=None, previous=None, threshold=.48, strength=None, row_solver=None):
    if strength is None:
        strength = image_stripe(bgr)
    if probabilities is None:  # Optical-only replay on older camera recordings.
        keep = strength > 18
        outer = np.zeros_like(strength, dtype=np.float32)
    else:
        probabilities = np.asarray(probabilities, dtype=np.float32)
        if probabilities.shape != (3, 56, 56) or not np.isfinite(probabilities).all():
            return []
        outer, branch = [cv2.resize(v, (224, 224)) for v in probabilities[1:]]
        keep = (np.maximum(outer, branch) >= threshold) & (strength >= 5)
    history = np.asarray(previous or [], dtype=float)
    if row_solver is not None:
        compiled = row_solver(keep, outer, history)
        if compiled is not None:
            return compiled
    paths = []
    # Evaluate all three-pixel row bands together. Widths, ordering and tie breaks stay identical.
    bands = (keep[ROWS-1].astype(np.uint8)+keep[ROWS]+keep[ROWS+1]) >= 2
    padded = np.zeros((len(ROWS),bgr.shape[1]+2),dtype=np.int8)
    padded[:,1:-1] = bands
    differences = np.diff(padded,axis=1)
    nearest = np.abs(history[:,1,None]-ROWS).argmin(axis=0) if len(history) else None
    for index,row in enumerate(ROWS):
        edges = differences[index]
        candidates = []
        for left, end in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
            width = end - left
            if width < 2 or width > 82:
                continue
            x = (left + end - 1) / 2.
            prior = abs(x - 112.) / 100.
            if len(history):
                previous_x,previous_y=history[nearest[index]]
                if abs(previous_y - row) <= 15:
                    prior = abs(x - previous_x) / 25.
            quality = 1. + 1.7 * float(outer[row, left:end].mean()) - min(prior, 4.) * .3
            best = (quality, [(x, int(row))])
            for score, pts in paths:
                dx, dy = x - pts[-1][0], pts[-1][1] - row
                if not 0 < dy <= 30 or abs(dx) > 2.4 * dy + 7:
                    continue
                slope = (pts[-1][0] - pts[-2][0]) / (pts[-2][1] - pts[-1][1]) if len(pts) > 1 else 0.
                value = score + quality + .8 - min(abs(dx / dy - slope), 3.) * .48 - (dy / 10 - 1) * .65
                if value > best[0]:
                    best = value, pts + [(x, int(row))]
            candidates.append(best)
        paths.extend(candidates)
    supported = [(score + pts[0][1] / 65., pts) for score, pts in paths
                 if len(pts) >= 3 and pts[0][1] >= 116 and pts[0][1] - pts[-1][1] >= 20]
    return max(supported, key=lambda item: item[0])[1] if supported else []


def ground_points(points, camera):
    uv = np.asarray(points, dtype=float)
    lens = camera["intrinsics_px"]
    xy = (uv - [lens["cx"], lens["cy"]]) / [lens["fx"], lens["fy"]]
    radius = np.linalg.norm(xy, axis=1)
    theta = radius.copy()
    for _ in range(6):
        coeff = camera["fisheye_coefficients"]
        f = theta * (1 + sum(k * theta**(2 * i + 2) for i, k in enumerate(coeff))) - radius
        df = 1 + sum((2 * i + 3) * k * theta**(2 * i + 2) for i, k in enumerate(coeff))
        theta -= f / np.maximum(df, .01)
    r = xy * (np.sin(theta) / np.maximum(radius, 1e-9))[:, None]
    z = np.cos(theta)
    pitch = math.radians(camera["pitch_down_deg"])
    s, c = math.sin(pitch), math.cos(pitch)
    down = c * r[:, 1] + s * z
    scale = (camera["height_m"] - .003) / np.maximum(down, .001)
    ground = np.column_stack((camera["forward_offset_m"] + scale * (c * z - s * r[:, 1]),
                              camera["lateral_offset_m"] - scale * r[:, 0]))
    return ground[(down > .05) & (ground[:, 0] > .005)]


class AutoTrack:
    mode, centered = "auto", False

    def __init__(self, profile):
        self.profile = profile
        self.policy = self
        self.scale = 1.
        self.frame_mask = None
        self.last_capture = None
        self.stop("startup")

    def stop(self, reason):
        self.cause, self.count, self.path = reason, 0, []
        self.choice = self.target = None
        self.requested_speed = self.estimated_speed = 0.
        self.control_time = None
        self.edge_sample = None
        self.observation = {"path": [], "reason": reason}

    def step(self, bgr, speed, now, captured):
        if (not np.isfinite([now, captured, speed]).all() or not 0 < speed <= 1
                or not 0 <= now - captured < MAX_AGE or bgr is None or bgr.shape != (224, 224, 3)
                or bgr.dtype != np.uint8 or (self.last_capture is not None and captured <= self.last_capture)):
            self.stop("invalid_or_stale")
            return None, "새 영상 대기"
        if self.last_capture is not None and captured - self.last_capture >= MAX_AGE:
            self.stop("capture_gap")
        self.last_capture = captured
        if self.frame_mask is None:
            self.stop("missing_model_observation")
            return None, "트랙 추론 대기"
        if self.profile.get("control_space") == "image":
            from image_follow import drive_image
            return drive_image(self, bgr, speed, now)
        path = trace_stripe(bgr, self.frame_mask, self.path, self.profile.get("track_probability", .48))
        if not path:
            self.stop("track_lost")
            return None, "트랙 대기"
        ground = ground_points(path, self.profile["camera"])
        if len(ground) < 2:
            self.stop("track_out_of_reach")
            return None, "차체 앞쪽 연결 확인"
        self.path, self.count = path, min(3, self.count + 1)
        self.observation = {"path": path, "consecutive": self.count}
        if self.count < 3:
            self.cause, self.target = "reacquire", None
            return None, "트랙 확인 {}/3".format(self.count)
        drive = self.profile["drive"]
        # Propagate only a speed estimate. Current-image evidence is still needed on every frame.
        if self.control_time is not None:
            dt = max(0., now - self.control_time)
            response = 1. - math.exp(-dt / max(.005, drive["time_constant_s"]))
            self.estimated_speed += response * (self.requested_speed - self.estimated_speed)
        self.control_time = now
        lag_distance = self.estimated_speed * (now - captured + drive["time_constant_s"])
        arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(ground, axis=0), axis=1))]
        preview_index = min(len(ground) - 1, max(1, int(np.searchsorted(arc, .065 + lag_distance))))
        near, far = ground[0], ground[preview_index]
        tangent = math.atan2(far[1] - near[1], max(.003, far[0] - near[0]))
        # Lateral intercept refers to the chassis, whose lens can sit well forward of the centre.
        look = max(.045, min(.13, far[0]))
        lateral = near[1] + (look + lag_distance - near[0]) * math.tan(float(np.clip(tangent, -1.12, 1.12)))
        curvature = 2 * lateral / (look * look + lateral * lateral) + .85 * math.sin(tangent) / look
        ratio = float(np.clip(curvature * drive["effective_track_separation_m"] * .5, -1, 1))
        dead = np.array([drive["left_deadband"], drive["right_deadband"]])
        vmax = drive["max_track_speed_m_s"] * np.array([drive["left_gain"], drive["right_gain"]])
        limit = np.minimum(1., speed)
        usable = np.maximum(0., (limit - dead) / (1. - dead)) * vmax
        cruise = min(usable) * (1 - .40 * abs(ratio)) * (.74 if len(path) < 7 else 1.)
        if cruise <= 0:
            self.stop("below_measured_onset")
            return None, "설정 출력에서 이동 불가"
        wheels = cruise * np.array([1 - ratio, 1 + ratio])
        wheels /= max(1., float(np.max(wheels / np.maximum(usable, 1e-9))))
        self.target = np.where(wheels > .0001, dead + (1 - dead) * wheels / vmax, 0.).clip(0, limit).tolist()
        self.requested_speed = float(wheels.mean())
        self.choice = {"action": "outer_track", "curvature_per_m": float(curvature),
                       "delay_compensation_m": float(lag_distance), "visible_preview_m": float(arc[preview_index])}
        self.cause = "tracking"
        return tuple(self.target), "외곽선 추종"


# A calibration click commands one finite pulse; idle, stale frames and disconnects send zero.
PULSES = {"straight": (.39, .39, .80), "left": (.24, .39, .65), "right": (.39, .24, .65),
          "sharp_left": (0., .39, .75), "sharp_right": (.39, 0., .75)}


class MeasureControl:
    mode, centered = "measure", False

    def __init__(self):
        self.policy, self.scale = self, 1.
        self.lock = threading.Lock()
        self.stop("idle")

    def stop(self, reason):
        with self.lock:
            self.until, self.target, self.choice = 0., None, None
            self.cause, self.observation = reason, {}

    def pulse(self, name, pair, seconds, now):
        left, right = pair
        if not np.isfinite([now, left, right, seconds]).all() or not (0 < seconds <= 1 and 0 <= left <= .39 and 0 <= right <= .39):
            raise ValueError("보정 명령 범위 오류")
        with self.lock:
            if now < self.until:
                return False
            self.until, self.target = now + seconds, [left, right]
            self.choice = {"action": "manual_pulse", "maneuver": name}
            return True

    def step(self, frame, speed, now, captured):
        if not 0 <= now - captured < MAX_AGE:
            self.stop("stale_capture")
        with self.lock:
            if now >= self.until or self.target is None:
                self.target, self.cause = None, "manual_idle"
                self.observation = {}
                return None, "다음 측정 대기"
            self.cause = "manual_pulse"
            self.observation = dict(self.choice)
            return tuple(self.target), self.choice["maneuver"]
