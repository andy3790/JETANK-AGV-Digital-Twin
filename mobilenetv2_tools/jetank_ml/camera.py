"""OpenCV fisheye projection; pixel centres are (column+.5, row+.5)."""
import numpy as np


def rays(uv, cam):
    uv = np.asarray(uv, dtype=np.float64).reshape(-1, 2)
    p = (uv - [cam["cx"], cam["cy"]]) / [cam["fx"], cam["fy"]]
    r = np.linalg.norm(p, axis=-1)
    theta = r.copy()
    d = cam["distortion"]
    for _ in range(15):
        f = theta * (1 + sum(d[i] * theta ** (2 * i + 2) for i in range(4))) - r
        df = 1 + sum((2 * i + 3) * d[i] * theta ** (2 * i + 2) for i in range(4))
        theta -= f / np.maximum(df, 1e-9)
    scale = np.sin(theta) / np.maximum(r, 1e-12)
    return np.concatenate((p * scale[:, None], np.cos(theta)[:, None]), axis=1)


def project(points, cam, frame_from_camera):
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    transform = np.asarray(frame_from_camera, dtype=np.float64)
    local = (points - transform[:3, 3]) @ transform[:3, :3]
    norm_xy = np.linalg.norm(local[:, :2], axis=1)
    theta = np.arctan2(norm_xy, local[:, 2])
    theta_d = theta * (1 + sum(cam["distortion"][i] * theta ** (2 * i + 2) for i in range(4)))
    uv = local[:, :2] * (theta_d / np.maximum(norm_xy, 1e-12))[:, None]
    uv = uv * [cam["fx"], cam["fy"]] + [cam["cx"], cam["cy"]]
    valid = (local[:, 2] > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < cam["width"]) & (uv[:, 1] >= 0) & (uv[:, 1] < cam["height"])
    return uv, valid, np.linalg.norm(local, axis=1)


def world_camera(cam):
    matrix = np.asarray(cam["world_from_camera_blender"], dtype=np.float64).copy()
    matrix[:3, 1:3] *= -1  # Blender right/up/back -> OpenCV right/down/forward.
    return matrix


def visible(points, cam, transform, depth, semantic, allowed_ids, tolerance=0.012, with_reasons=False):
    uv, valid, distance = project(points, cam, transform)
    ij = np.floor(uv).astype(int)
    ij[:, 0] = np.clip(ij[:, 0], 0, cam["width"] - 1)
    ij[:, 1] = np.clip(ij[:, 1], 0, cam["height"] - 1)
    measured = depth[ij[:, 1], ij[:, 0]]
    ids = semantic[ij[:, 1], ij[:, 0]]
    seen = valid & (measured > 0) & (abs(measured - distance) <= tolerance) & np.isin(ids, allowed_ids)
    if not with_reasons:
        return seen, uv
    # Diagnostics do not promote hidden targets into coordinate labels.
    transform = np.asarray(transform, dtype=np.float64)
    local = (np.asarray(points).reshape(-1, 3) - transform[:3, 3]) @ transform[:3, :3]
    reasons = np.full(len(uv), "surface_mismatch", dtype=object)
    reasons[(measured > 0) & (measured < distance - tolerance)] = "occluded"
    reasons[measured <= 0] = "no_depth"
    reasons[~valid] = "outside_image"
    reasons[local[:, 2] <= 0] = "behind_camera"
    reasons[seen] = "visible"
    return seen, uv, reasons.tolist()


def pixels_to_ground(uv, cam):
    transform = np.asarray(cam["body_from_camera_opencv"], dtype=np.float64)
    if transform.shape != (4, 4) or not np.isfinite(transform).all():
        raise ValueError("A measured 4x4 body_from_camera_opencv is required")
    if not np.allclose(transform[3], [0, 0, 0, 1]) or not np.allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-4) or np.linalg.det(transform[:3, :3]) < 0.99:
        raise ValueError("Extrinsics must be a proper rigid transform")
    rays_body = rays(uv, cam) @ transform[:3, :3].T
    origin = transform[:3, 3]
    t = (cam.get("ground_z_m", 0.003) - origin[2]) / np.where(abs(rays_body[:, 2]) > 1e-9, rays_body[:, 2], np.nan)
    if not np.isfinite(t).all() or np.any(t <= 0):
        raise ValueError("Selected pixel ray does not intersect the ground in front of the camera")
    return (origin + t[:, None] * rays_body)[:, :2]
