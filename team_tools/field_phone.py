"""Recover chassis pose from a fixed phone video and two colored chassis stickers."""
from pathlib import Path
import cv2
import numpy as np
from scipy.ndimage import median_filter


def plane_transform(corners, side):
    points = np.asarray(corners, np.float32)
    if points.shape != (4, 2) or not cv2.isContourConvex(points) or abs(cv2.contourArea(points)) < 100:
        raise ValueError("Four ordered mat corners required")
    target = np.float32([[-.5, .5], [.5, .5], [.5, -.5], [-.5, -.5]]) * side
    return cv2.getPerspectiveTransform(points, target)


def locate(hsv, center, hue, radius):
    h, w = hsv.shape[:2]
    x, y = np.rint(center).astype(int)
    x0, y0 = max(0, x - radius), max(0, y - radius)
    part = hsv[y0:min(h, y + radius + 1), x0:min(w, x + radius + 1)]
    dh = np.abs(part[:, :, 0].astype(int) - hue)
    mask = ((np.minimum(dh, 180 - dh) < 10) & (part[:, :, 1] > 95) & (part[:, :, 2] > 55)).astype(np.uint8)
    n, _, stat, centroids = cv2.connectedComponentsWithStats(mask)
    ids = [i for i in range(1, n) if stat[i, cv2.CC_STAT_AREA] >= 5 and max(stat[i, 2:4]) < radius * 1.7]
    if not ids:
        return None
    coords = centroids[ids] + [x0, y0]
    best = coords[np.argmin(np.linalg.norm(coords - center, axis=1))]
    return best if np.linalg.norm(best - center) < radius * .9 else None


def phone_poses(run, meta, root, frames):
    pairs = np.asarray([[phone, frames[int(n)]["capture_mono_s"]] for phone, n in run["sync"]], dtype=float)
    if len(pairs) != 2 or np.min(pairs[1] - pairs[0]) <= 0:
        raise ValueError("Two ordered shared visible sync events required")
    rate = (pairs[1, 1] - pairs[0, 1]) / (pairs[1, 0] - pairs[0, 0])
    if not .97 <= rate <= 1.03:
        raise ValueError("Phone and Jetson synchronization mismatch")
    h = plane_transform(run["corners_px"], meta["mat_side_m"])
    height, marker = meta["phone_height_m"], meta["marker_height_m"]
    if not 0 <= marker < height or not np.isfinite([height, marker]).all():
        raise ValueError("Invalid vertical measurement")
    foot = np.asarray(meta["phone_foot_xy_m"], float)
    centers = np.array(run["stickers_px"], float)
    if centers.shape != (2, 2):
        raise ValueError("Front and rear sticker centres required")
    cap = cv2.VideoCapture(str(root / run["video"]))
    if not cap.isOpened():
        raise ValueError("Cannot decode phone video")
    cap.set(cv2.CAP_PROP_POS_MSEC, 1000 * pairs[0, 0])
    stamps, pose = [], []
    hues = None
    previous = None
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.
            if previous is not None and t <= previous:
                raise ValueError("Video presentation timestamps unavailable or out of order")
            previous = t
            if t > pairs[1, 0] + .001:
                break
            hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
            if hues is None:
                hues = [int(hsv[int(round(y)), int(round(x)), 0]) for x, y in centers]
            found = [locate(hsv, pt, hue, max(10, round(bgr.shape[1] * .025))) for pt, hue in zip(centers, hues)]
            if any(p is None for p in found):
                continue
            candidate = np.asarray(found, np.float32)
            floor = cv2.perspectiveTransform(candidate[None], h)[0]
            corrected = foot + (floor - foot) * (1 - marker / height)
            delta = corrected[0] - corrected[1]
            if abs(np.linalg.norm(delta) - meta["marker_spacing_m"]) > max(.005, .12 * meta["marker_spacing_m"]):
                continue
            centers = candidate
            xy = corrected.mean(axis=0)
            stamps.append(pairs[0, 1] + (t - pairs[0, 0]) * rate)
            pose.append([*xy, np.arctan2(delta[1], delta[0])])
    finally:
        cap.release()
    times = np.array(stamps)
    if len(times) < 12 or np.max(np.diff(times)) > .15 or times[0] > pairs[0, 1] + .15 or times[-1] < pairs[1, 1] - .15:
        raise ValueError("Phone sticker track incomplete (%d valid poses, largest gap %.3fs); check seeds, timing and marker spacing"
                         % (len(times), float(np.max(np.diff(times))) if len(times) > 1 else 0.))
    pose = np.array(pose)
    pose[:, 2] = np.unwrap(pose[:, 2])
    return times, median_filter(pose, size=(3, 1), mode="nearest")


def interpolate(times, value, t):
    t = np.asarray(t)
    if np.min(t) < times[0] - .03 or np.max(t) > times[-1] + .03:
        raise ValueError("Measurement lies outside synchronized video")
    return np.stack([np.interp(t, times, col) for col in value.T], axis=-1)
