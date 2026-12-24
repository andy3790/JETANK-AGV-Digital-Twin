"""Planar extrinsic calibration from measured body-frame ground points.

Uses existing measured fisheye K/D. This does not estimate intrinsics from track photos.
"""
import numpy as np
from .camera import rays, project, pixels_to_ground
from .common import file_hash, read_json, require_new, write_json


def fit_extrinsics(camera, correspondences, max_pixel_error=2.0, max_ground_error_m=0.01):
    if camera.get("intrinsics_status", camera.get("status")) != "measured":
        raise ValueError("Calibrate intrinsic K/D first; estimated FOV values cannot become measured by this fit")
    if camera.get("projection") != "opencv_fisheye" or (camera.get("width"), camera.get("height")) != (224, 224):
        raise ValueError("Expected the exact 224x224 fisheye camera profile")
    if correspondences.get("measurement_status") != "measured":
        raise ValueError("Body-frame distances must be physically measured")
    points = correspondences["points"]
    training = [p for p in points if p["split"] == "fit"]
    heldout = [p for p in points if p["split"] == "check"]
    if len(training) < 6 or len(heldout) < 4:
        raise ValueError("Need at least 6 fit points and 4 separate check points across the ground plane")
    xy = np.asarray([p["body_xy_m"] for p in training], float)
    uv = np.asarray([p["uv_px"] for p in training], float)
    if not np.isfinite(xy).all() or not np.isfinite(uv).all() or np.linalg.matrix_rank(xy - xy.mean(0)) < 2:
        raise ValueError("Calibration points must be finite and non-collinear")
    if set(map(tuple, xy)).intersection(tuple(p["body_xy_m"]) for p in heldout):
        raise ValueError("Check points must be independent of fit points")
    check_xy = np.asarray([p["body_xy_m"] for p in heldout], float)
    if np.linalg.matrix_rank(check_xy - check_xy.mean(0)) < 2:
        raise ValueError("Check points must span the ground plane, not one line")
    unit = rays(uv, camera)
    if np.any(unit[:, 2] <= 0):
        raise ValueError("Calibration pixels must be in the forward camera hemisphere")
    norm = unit[:, :2] / unit[:, 2:]
    matrix = []
    for (x, y), (u, v) in zip(xy, norm):
        matrix += [[-x, -y, -1, 0, 0, 0, u*x, u*y, u], [0, 0, 0, -x, -y, -1, v*x, v*y, v]]
    _, _, vh = np.linalg.svd(np.asarray(matrix))
    h = vh[-1].reshape(3, 3)
    scale = 2 / (np.linalg.norm(h[:, 0]) + np.linalg.norm(h[:, 1]))
    # The body origin can be behind the forward-mounted camera. Resolve sign using
    # observed calibration points, not the translation's Z component at the origin.
    if np.median((np.c_[xy, np.ones(len(xy))] @ h.T)[:, 2]) < 0:
        scale = -scale
    first, second = h[:, 0] * scale, h[:, 1] * scale
    rotation = np.stack((first, second, np.cross(first, second)), axis=1)
    u, _, vh = np.linalg.svd(rotation)
    correction = np.diag([1, 1, np.linalg.det(u @ vh)])
    rotation = u @ correction @ vh
    ground_z = camera.get("ground_z_m", 0.003)
    translation = h[:, 2] * scale - rotation[:, 2] * ground_z
    transform = np.eye(4)
    transform[:3, :3] = rotation.T
    transform[:3, 3] = -rotation.T @ translation
    if transform[2, 3] <= ground_z:
        raise ValueError("Fitted camera is below the ground plane; check axes and point order")
    fitted = dict(camera, body_from_camera_opencv=transform.tolist(), status="fit_unverified")
    report = {}
    for name, rows in (("fit", training), ("check", heldout)):
        measured = np.asarray([p["body_xy_m"] for p in rows], float)
        pixels = np.asarray([p["uv_px"] for p in rows], float)
        xyz = np.c_[measured, np.full(len(rows), ground_z)]
        predicted, in_frame, _ = project(xyz, fitted, transform)
        pixel_error = np.linalg.norm(predicted - pixels, axis=1)
        ground_error = np.linalg.norm(pixels_to_ground(pixels, fitted) - measured, axis=1)
        report[name] = {"count": len(rows), "max_pixel_error": float(pixel_error.max()), "mean_pixel_error": float(pixel_error.mean()), "max_ground_error_m": float(ground_error.max()), "all_in_frame": bool(in_frame.all())}
    check = report["check"]
    passed = check["all_in_frame"] and check["max_pixel_error"] <= max_pixel_error and check["max_ground_error_m"] <= max_ground_error_m
    fitted["status"] = "measured" if passed else "fit_failed_validation"
    fitted["extrinsics_validation"] = dict(report, passed=bool(passed), limits={"pixel": max_pixel_error, "ground_m": max_ground_error_m})
    return fitted


def calibrate_ground(camera_file, points_file, output, max_pixel_error=2.0, max_ground_error_m=0.01):
    require_new(output)
    result = fit_extrinsics(read_json(camera_file), read_json(points_file), max_pixel_error, max_ground_error_m)
    result["provenance"] = {"intrinsics_sha256": file_hash(camera_file), "points_sha256": file_hash(points_file)}
    write_json(output, result)
    return {"camera": str(output), "passed": result["extrinsics_validation"]["passed"], "validation": result["extrinsics_validation"]}
