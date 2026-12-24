"""Adjacent-frame optical flow and rigid motion of a flat, static floor."""

from numbers import Real

import cv2
import numpy as np

from ._projection import SIZE, _body_to_pixels, pixels_to_body


_MIN_POINTS = 8
_LK = dict(winSize=(25, 25), maxLevel=3,
           criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.015))
_FLOOR = np.zeros((SIZE, SIZE), np.uint8)
_FLOOR[80:214, 8:216] = 255


def _invalid(reason, inliers=0, residual_px=None):
    return dict(dx_W=None, dy_W=None, dyaw_rad=None, residual_px=residual_px,
                inliers=int(inliers), valid=False, reason=reason)


def _track(first, last):
    """road_head_audit.ground_pairs for one interval, with explicit failures."""
    p = cv2.goodFeaturesToTrack(first, 120, 0.009, 5, mask=_FLOOR, blockSize=5)
    if p is None or len(p) < _MIN_POINTS:
        return None, "too_few_features"

    q, ok, _ = cv2.calcOpticalFlowPyrLK(first, last, p, None, **_LK)
    if q is None or ok is None:
        return None, "forward_lk"
    u, v = q[:, 0].T
    keep = (ok[:, 0] > 0) & (u >= 6) & (u <= 218) & (v >= 72) & (v <= 216)
    p, q = p[keep], q[keep]
    if len(p) < _MIN_POINTS:
        return None, "forward_lk"
    reverse, back, _ = cv2.calcOpticalFlowPyrLK(last, first, q, None, **_LK)
    if reverse is None or back is None:
        return None, "backward_lk"
    error = np.linalg.norm(reverse[:, 0] - p[:, 0], axis=1)
    keep = (back[:, 0] > 0) & (error < 0.8)
    a, b = p[keep, 0], q[keep, 0]
    if len(a) < _MIN_POINTS:
        return None, "backward_lk"

    # A local pixel homography only screens matches. It is not the pose model.
    model, use = cv2.findHomography(a, b, cv2.RANSAC, 1.75)
    if model is None or use is None or use.sum() < max(_MIN_POINTS, 0.55 * len(a)):
        return None, "no_consensus"
    mask = use[:, 0] != 0
    return (a[mask], b[mask]), None


def _distributed(uv, xy):
    if np.min(np.ptp(uv, axis=0)) < 16:
        return False
    # A long diagonal strip can span both axes but still be nearly collinear.
    minor = np.linalg.svd(uv - uv.mean(axis=0), compute_uv=False)[-1]
    return minor >= 2 * np.sqrt(len(uv)) and np.var(xy, axis=0).sum() >= 0.012**2


def _fit(start, end):
    """Fit a = R(yaw) b + translation as in field_v3.body_increment."""
    a, va = pixels_to_body(start)
    b, vb = pixels_to_body(end)
    use = np.flatnonzero(va & vb)
    minimum = max(_MIN_POINTS, 0.60 * len(a))
    if len(use) < minimum:
        return _invalid("too_few_ground_points")

    # Each refit removes at least one track permanently. With at most 120
    # candidates and 60% required, this takes at most 49 fits.
    while True:
        ac, bc = a[use].mean(axis=0), b[use].mean(axis=0)
        da, db = a[use] - ac, b[use] - bc
        cross = np.sum(db[:, 0] * da[:, 1] - db[:, 1] * da[:, 0])
        yaw = np.arctan2(cross, np.sum(da * db))
        c, s = np.cos(yaw), np.sin(yaw)
        rotation = np.array([[c, -s], [s, c]])
        delta = ac - rotation @ bc
        predicted = _body_to_pixels((a[use] - delta) @ rotation)
        error = np.linalg.norm(predicted - end[use], axis=1)
        residual = float(np.median(error))
        keep = error <= max(1.0, 2.5 * residual)
        if keep.all():
            break
        use = use[keep]
        if len(use) < minimum:
            return _invalid("too_few_inliers", len(use))

    count = len(use)
    if not (_distributed(start[use], a[use]) and _distributed(end[use], b[use])):
        return _invalid("poor_spread", count, residual)
    if residual > 1.4:
        return _invalid("high_residual", count, residual)
    return dict(dx_W=float(delta[0]), dy_W=float(delta[1]), dyaw_rad=float(yaw),
                residual_px=residual, inliers=count, valid=True, reason="ok")


def estimate_pair(prev_bgr, curr_bgr, dt_s):
    """Current pose in the previous body frame. dt_s is the capture interval."""
    if not isinstance(dt_s, Real) or not 0.020 <= dt_s <= 0.160:
        return _invalid("invalid_dt")
    for image in (prev_bgr, curr_bgr):
        if image is None:
            return _invalid("missing_frame")
        if (not isinstance(image, np.ndarray) or image.dtype != np.uint8
                or image.shape != (SIZE, SIZE, 3)):
            return _invalid("invalid_frame")
    first = cv2.cvtColor(prev_bgr, cv2.COLOR_BGR2GRAY)
    last = cv2.cvtColor(curr_bgr, cv2.COLOR_BGR2GRAY)
    pair, reason = _track(first, last)
    if pair is None:
        return _invalid(reason)
    return _fit(*pair)
