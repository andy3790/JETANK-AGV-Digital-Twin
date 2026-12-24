"""Equidistant camera_fit.ground/project in the instantaneous body frame."""

import json
from .._profile import CAMERA_CONFIG as _CONFIG

import numpy as np


_MAT_SURFACE = 0.003  # Same reference plane as field_v2/camera_fit.py.
_MAX_RADIUS_W = 0.35  # Horizontal range from the camera foot, not the body origin.
SIZE = 224


def _read_camera():
    config = json.loads(_CONFIG.read_bytes())
    camera = config["camera"]
    image = config["image"]
    fx, fy, cx, cy = camera["intrinsics_px"]
    if (camera["projection"] != "opencv_fisheye"
            or camera["fisheye_coefficients"] != [0, 0, 0, 0]
            or (image["width"], image["height"]) != (SIZE, SIZE)
            or camera["intrinsics_reference_size"] != [SIZE, SIZE]
            or (cx, cy) != (SIZE / 2, SIZE / 2)):
        raise ValueError("Expected the 224×224 equidistant field camera profile")
    side = config["track"]["map_side_m"]
    height = camera["height_m"] - _MAT_SURFACE
    offset = np.array([camera["forward_offset_m"], camera["lateral_offset_m"]])
    pitch = np.deg2rad(camera["pitch_down_deg"])
    if min(fx, fy, height, side) <= 0 or not np.isfinite(
        [fx, fy, height, side, *offset, pitch]
    ).all():
        raise ValueError("Invalid camera geometry or map scale")
    # config uses image-edge coordinates. Integer (u,v) here denotes a pixel center.
    return (np.array([fx, fy]), np.array([cx, cy]) - 0.5, height / side,
            offset / side, np.sin(pitch), np.cos(pitch))


_FOCAL, _CENTER, _HEIGHT_W, _OFFSET_W, _SIN, _COS = _read_camera()


def pixels_to_body(uv_px):
    """Map (N,2) pixel centers to forward/left W. Invalid rows are NaN and False."""
    uv = np.asarray(uv_px, dtype=np.float64)
    if uv.ndim != 2 or uv.shape[1] != 2:
        raise ValueError("uv_px must have shape (N, 2)")
    xy = np.full(uv.shape, np.nan)
    inside = (np.isfinite(uv) & (uv >= 0) & (uv <= SIZE - 1)).all(axis=1)
    u, v = ((uv[inside] - _CENTER) / _FOCAL).T
    theta = np.hypot(u, v)
    # Unit rays are equivalent to the fitted tan(theta) model in its forward
    # hemisphere. Test the actual downward component before dividing by it.
    scale = np.sinc(theta / np.pi)
    right, below, depth = u * scale, v * scale, np.cos(theta)
    down = depth * _SIN + below * _COS
    forward = depth * _COS - below * _SIN
    near = (theta < np.pi / 2) & (down > 0)
    near &= _HEIGHT_W * np.hypot(forward, right) <= _MAX_RADIUS_W * down
    valid = np.zeros(len(uv), dtype=bool)
    valid[inside] = near
    xy[valid] = (_OFFSET_W + np.column_stack((forward[near], -right[near]))
                 * (_HEIGHT_W / down[near, None]))
    return xy, valid


def _body_to_pixels(xy_W):
    """Forward projection of floor points, used to score the fitted motion."""
    along, left = (xy_W - _OFFSET_W).T
    below = _HEIGHT_W * _COS - along * _SIN
    depth = _HEIGHT_W * _SIN + along * _COS
    radius = np.hypot(left, below)
    factor = np.arctan2(radius, depth) / np.maximum(radius, 1e-12)
    return _CENTER + np.column_stack((-left, below)) * factor[:, None] * _FOCAL
