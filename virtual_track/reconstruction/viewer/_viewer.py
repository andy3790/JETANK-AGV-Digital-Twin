"""Accumulate projected camera samples and render without a window."""

from collections.abc import Mapping
import math
from numbers import Real

import cv2
import numpy as np

from ..geometry import pixels_to_body


IMAGE_SIZE = 224
MAP_SIZE = 560
BACKGROUND = (30, 23, 19)
PANEL = (40, 32, 26)
TEXT = (232, 236, 240)
MUTED = (167, 151, 133)
FOV_COLOR = (249, 211, 107)
ROAD_COLOR = (84, 193, 251)
TRACE_COLOR = (156, 224, 90)
MARKERS = {
    "red": (1, (103, 100, 249)), "orange": (2, (94, 169, 255)),
    "yellow": (3, (111, 224, 255)), "green": (4, (137, 227, 123)),
    "blue": (5, (253, 174, 110)),
}


def finite(value):
    if not isinstance(value, Real) or isinstance(value, (bool, np.bool_)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _path_points(path):
    if (not isinstance(path, (list, tuple, np.ndarray))
            or isinstance(path, np.ndarray) and path.ndim == 0):
        return np.empty((0, 2))
    # Preserve missing samples as breaks in both the image and projected line.
    points = np.full((len(path), 2), np.nan)
    for index, point in enumerate(path):
        if (isinstance(point, (list, tuple, np.ndarray))
                and (not isinstance(point, np.ndarray) or point.ndim == 1)
                and len(point) == 2 and all(finite(v) and 0 <= v <= IMAGE_SIZE - 1 for v in point)):
            points[index] = point
    return points


def _draw_path(layer, points, source_points, valid, color):
    for index in np.flatnonzero(valid):
        point = tuple(np.rint(points[index]).astype(int))
        if (index > 0 and valid[index - 1]
                and np.linalg.norm(source_points[index] - source_points[index - 1]) <= 35):
            previous = tuple(np.rint(points[index - 1]).astype(int))
            cv2.line(layer, previous, point, color, 1)
        else:
            cv2.circle(layer, point, 1, color, -1)


def _marker_pixels(image, label, ground):
    hue, sat, val = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2HSV))
    ranges = {"red": ((0, 9), (174, 180)), "orange": ((9, 20),),
              "yellow": ((20, 39),), "green": ((40, 89),), "blue": ((104, 141),)}
    mask = np.zeros(hue.shape, bool)
    for lower, upper in ranges[label]:
        mask |= (hue >= lower) & (hue < upper)
    mask &= ground & (sat >= 74) & (val >= 76)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    # A recorded color name has no position. Retain candidate regions from this image.
    keep = stats[:, cv2.CC_STAT_AREA] >= 12
    keep[0] = False
    return keep[labels]


class Viewer:
    """Consume 1A frames and matching 1C poses in replay order, starting empty."""

    def __init__(self, *, map_span_W=2.4, data_label="RECORDED CAMERA"):
        if not finite(map_span_W) or not 0.2 <= map_span_W <= 100:
            raise ValueError("map_span_W must be in [0.2, 100]")
        self.map_span_W = map_span_W
        self.data_label = data_label
        self._scale = MAP_SIZE / map_span_W
        v, u = np.indices((IMAGE_SIZE, IMAGE_SIZE))
        body, valid = pixels_to_body(np.column_stack((u.ravel(), v.ravel())))
        self._ground = valid.reshape(IMAGE_SIZE, IMAGE_SIZE)
        self._body = body[valid]
        self._background = self._make_grid()
        self.reset()

    def reset(self):
        """Clear the recording identity, every map layer and the current display."""
        shape = (MAP_SIZE, MAP_SIZE)
        self.observed = np.zeros(shape, bool)
        self.texture = np.zeros((*shape, 3), np.uint8)
        self.centerline = np.zeros(shape, bool)
        self.marker_candidates = np.zeros(shape, np.uint8)
        self.trajectory = np.zeros(shape, np.uint8)
        self.current_view = np.zeros(shape, bool)
        self.accumulated_frames = 0
        self._session = None
        self._last_track_point = None
        self._last_timed_frame = None
        self._has_mock_trajectory = False
        self._robot = None
        self._image = None
        self._overlay = None
        self.status = {"state": "empty", "observed_pixels": 0, "accumulated_frames": 0,
                       "robot_visible": False}

    def render_step(self, frame, pose):
        """Update with this frame only and return the current screen as uint8 BGR."""
        self._consume(frame, pose)
        return self.render()

    def _grid_points(self, xy):
        # World +x is up, world +y is left.
        return (MAP_SIZE - 1) * 0.5 - xy[:, ::-1] * self._scale

    def _inside(self, points):
        return ((points >= -0.5) & (points < MAP_SIZE - 0.5)).all(axis=1)

    def _consume(self, frame, pose):
        self.current_view.fill(False)
        self._robot = None
        session, frame_id, stamp = (frame.get(k) for k in ("session_key", "frame_id", "capture_mono_s"))
        frame_reason = None
        gap = 0
        if not isinstance(session, str) or not session or type(frame_id) is not int or frame_id < 0:
            frame_reason = "missing_frame_identity"
        elif self._session is not None and self._session != session:
            frame_reason = "session_changed"
        else:
            self._session = session
            if not finite(stamp):
                frame_reason = frame.get("reason") or "missing_capture_time"
            else:
                timed_frame = True
                if self._last_timed_frame is not None:
                    last_id, last_stamp = self._last_timed_frame
                    if frame_id <= last_id or stamp < last_stamp:
                        timed_frame = False
                        frame_reason = "duplicate_or_unordered_frame"
                    elif frame_id > last_id + 1:
                        gap = frame_id - last_id - 1
                if timed_frame:
                    self._last_timed_frame = (frame_id, stamp)

        image = frame.get("bgr")
        has_image = (isinstance(image, np.ndarray) and image.shape == (IMAGE_SIZE, IMAGE_SIZE, 3)
                     and image.dtype == np.uint8)
        if not frame_reason and (frame.get("valid") is not True or not has_image):
            frame_reason = frame.get("reason") or "image_unavailable"
        path = _path_points(frame.get("path_px"))
        source_path_valid = np.isfinite(path).all(axis=1)
        landmark = frame.get("landmark")
        label = landmark if isinstance(landmark, str) else None
        self._image = image.copy() if has_image else None
        self._overlay = image.copy() if has_image else None
        candidate = None
        if has_image:
            _draw_path(self._overlay, path, path, source_path_valid, ROAD_COLOR)
            if label in MARKERS:
                candidate = _marker_pixels(image, label, self._ground)
                edge, _ = cv2.findContours(candidate.astype(np.uint8), cv2.RETR_EXTERNAL,
                                           cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(self._overlay, edge, -1, MARKERS[label][1], 1)

        pose = pose if isinstance(pose, Mapping) else {}
        confidence = pose.get("confidence")
        confidence_ok = finite(confidence) and 0 <= confidence <= 1
        coordinates = tuple(pose.get(k) for k in ("x_W", "y_W", "yaw_rad"))
        pose_reason = None
        if not pose:
            pose_reason = "pose_missing"
        elif (type(pose.get("frame_id")) is not int
              or (pose.get("session_key"), pose["frame_id"]) != (session, frame_id)):
            pose_reason = "pose_frame_mismatch"
        elif ("capture_mono_s" in pose and pose["capture_mono_s"] != stamp):
            pose_reason = "pose_time_mismatch"
        elif pose.get("valid") is not True:
            pose_reason = pose.get("reason") or "pose_invalid"
        elif not confidence_ok or not all(map(finite, coordinates)):
            pose_reason = "invalid_pose_values"

        ground_updated = False
        # The margin covers all ground-ray offsets from the body.
        if (not frame_reason and not pose_reason
                and max(abs(value) for value in coordinates[:2]) <= self.map_span_W / 2 + 1):
            x, y, yaw = map(float, coordinates)
            origin = np.array([x, y])
            ground_updated = self._accumulate_ground(image, path, label, candidate, origin, yaw)
            self._update_track(origin, yaw, frame_id)
        else:
            self._last_track_point = None
        robot_visible = self._robot is not None
        mock_pose = pose.get("source") == "mock"
        self._has_mock_trajectory |= (ground_updated or robot_visible) and mock_pose
        self.accumulated_frames += int(ground_updated)
        self.status = {
            "state": "mapped" if ground_updated else "paused_mapping",
            "session_key": session, "frame_id": frame_id,
            "capture_mono_s": float(stamp) if finite(stamp) else None,
            "frame_reason": frame_reason,
            "missing_fields": list(frame.get("missing_fields") or ()),
            "missing_before": gap, "has_image": has_image, "has_path": bool(source_path_valid.any()),
            "landmark": label, "pose_reason": pose_reason,
            "confidence": float(confidence) if confidence_ok and not pose_reason else None,
            "pose_source": pose.get("source"), "mock_pose": mock_pose,
            "mock_trajectory": self._has_mock_trajectory,
            "map_reason": None if ground_updated else (frame_reason or pose_reason or "outside_map"),
            "observed_pixels": int(np.count_nonzero(self.observed)),
            "view_pixels": int(np.count_nonzero(self.current_view)),
            "accumulated_frames": self.accumulated_frames,
            "robot_visible": robot_visible,
        }

    def _accumulate_ground(self, image, path, label, candidate, origin, yaw):
        sin, cos = np.sin(yaw), np.cos(yaw)
        rotation = np.array([[cos, -sin], [sin, cos]])
        ground_points = self._grid_points(self._body @ rotation.T + origin)
        keep = self._inside(ground_points)
        if not keep.any():
            return False
        # Half-up quantization matches the inclusive lower and exclusive upper bounds.
        col, row = np.floor(ground_points[keep] + 0.5).astype(int).T
        flat = row * MAP_SIZE + col
        # Pick the last image sample per cell deterministically when rays overlap.
        _, samples = np.unique(flat[::-1], return_index=True)
        winner = len(flat) - 1 - samples
        rr, cc = row[winner], col[winner]
        self.texture[rr, cc] = image[self._ground][keep][winner]
        self.current_view[rr, cc] = True
        self.observed[rr, cc] = True

        xy, valid = pixels_to_body(path)
        projected = self._grid_points(xy @ rotation.T + origin)
        line = np.zeros(self.observed.shape, np.uint8)
        _draw_path(line, projected, path, valid & self._inside(projected), 1)
        self.centerline |= (line != 0) & self.current_view
        if candidate is not None:
            match = candidate[self._ground][keep]
            self.marker_candidates[row[match], col[match]] = MARKERS[label][0]
        return True

    def _update_track(self, origin, yaw, frame_id):
        ground_origin = self._grid_points(origin[None])
        if not self._inside(ground_origin)[0]:
            self._last_track_point = None
            return
        point = tuple(np.floor(ground_origin[0] + 0.5).astype(int))
        previous = self._last_track_point
        if previous is not None and previous[0] + 1 == frame_id:
            cv2.line(self.trajectory, previous[1], point, 1, 1)
        else:
            cv2.circle(self.trajectory, point, 1, 1, -1)
        self._last_track_point = (frame_id, point)
        self._robot = (point, yaw)

    def _make_grid(self):
        grid = np.full((MAP_SIZE, MAP_SIZE, 3), BACKGROUND, np.uint8)
        spacing = max(16, round(0.2 * self._scale))
        center = MAP_SIZE // 2
        for coord in range(center % spacing, MAP_SIZE, spacing):
            color = (54, 45, 37) if coord == center else (41, 33, 27)
            grid[coord, :] = color
            grid[:, coord] = color
        return grid

    def render(self):
        """Return a fresh composite of the current state without changing any layer."""
        board = self._background.copy()
        board[self.observed] = self.texture[self.observed]
        board[self.centerline] = ROAD_COLOR
        for code, color in MARKERS.values():
            mask = self.marker_candidates == code
            if mask.any():
                pixels = board[mask]
                board[mask] = cv2.addWeighted(pixels, 0.30, np.full_like(pixels, color), 0.70, 0)
        if self.current_view.any():
            footprint = cv2.morphologyEx(self.current_view.astype(np.uint8), cv2.MORPH_CLOSE,
                                         np.ones((7, 7), np.uint8))
            outline, _ = cv2.findContours(footprint, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(board, outline, -1, FOV_COLOR, 1)
        board[self.trajectory != 0] = TRACE_COLOR
        if self._robot is not None:
            point, yaw = self._robot
            tip = (round(point[0] - np.sin(yaw) * 12), round(point[1] - np.cos(yaw) * 12))
            # Translate both endpoints together, with room for the arrowhead and stroke.
            inset = 7
            last = MAP_SIZE - 1 - inset
            shift_x, shift_y = (
                max(0, inset - min(start, end)) - max(0, max(start, end) - last)
                for start, end in zip(point, tip)
            )
            arrow_start = (point[0] + shift_x, point[1] + shift_y)
            arrow_tip = (tip[0] + shift_x, tip[1] + shift_y)
            cv2.circle(board, point, 4, TRACE_COLOR, -1, cv2.LINE_AA)
            cv2.arrowedLine(board, arrow_start, arrow_tip, TRACE_COLOR, 2, cv2.LINE_AA,
                            tipLength=0.35)

        screen = np.full((638, 838, 3), PANEL, np.uint8)
        screen[40:600, 16:576] = board
        screen[40:264, 598:822] = BACKGROUND if self._image is None else self._image
        screen[306:530, 598:822] = BACKGROUND if self._overlay is None else self._overlay
        _text(screen, "OBSERVED MAP", 16, 27)
        _text(screen, "ORIGINAL CAMERA", 598, 27)
        _text(screen, "TRACK OVERLAY", 598, 293)
        _text(screen, self.data_label, 598, 554, MUTED, 0.45)
        if self._image is None:
            _text(screen, "NO FRAME", 663, 156, MUTED)
            _text(screen, "NO FRAME", 663, 422, MUTED)

        status = self.status
        state = status["state"]
        _text(screen, {"empty": "BEFORE FIRST FRAME", "mapped": "MAPPING",
                       "paused_mapping": "MAP UPDATE PAUSED"}[state], 598, 574,
              TRACE_COLOR if state == "mapped" else ROAD_COLOR, 0.46)
        confidence = status.get("confidence")
        _text(screen, f"POSE CONFIDENCE {confidence:.2f}" if confidence is not None
              else "POSE CONFIDENCE --", 598, 594, MUTED, 0.45)
        if status.get("mock_pose") or status.get("mock_trajectory"):
            _text(screen, "MOCK TRAJECTORY", 598, 617, ROAD_COLOR, 0.5)
        _text(screen, f"{status['observed_pixels']:,} observed px   |   +x up  +y left   |   "
              f"{self.map_span_W:g} W across", 16, 622, MUTED, 0.47)
        return screen


def _text(image, value, x, y, color=TEXT, scale=0.52):
    cv2.putText(image, value, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)
