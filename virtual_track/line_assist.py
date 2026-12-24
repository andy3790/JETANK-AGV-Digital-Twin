"""RGB-only dark tape following for the collision study's 224px fisheye feed."""
import numpy as np


def trace(rgb):
    """Find a continuous narrow band with brighter flanks on both sides."""
    if np.shape(rgb) != (224, 224, 3):
        return []
    value = np.max(rgb, axis=2).astype(float)
    path = []
    for y in range(208, 63, -8):
        row = value[y-1:y+2].mean(axis=0)
        edges = np.flatnonzero(np.diff(np.r_[False, row < 116, False]))
        choices = []
        for lo, hi in edges.reshape(-1, 2):
            if lo < 5 or hi > 219 or not 4 <= hi-lo <= 12 + .14*y:
                continue
            flank = min(row[lo-5:lo-1].mean(), row[hi+1:hi+5].mean())
            dark = row[lo+1:hi-1].mean()
            if dark > 108 or flank-dark < 28:
                continue
            x = (lo+hi)/2
            if path and abs(x-path[-1][1]) > 4 + .95*(path[-1][0]-y):
                continue
            choices.append(x)
        if choices:
            reference = path[-1][1] if path else 112
            path.append((y, min(choices, key=lambda x: abs(x-reference))))
        # A crossing or a highlight can merge the edges for several rows.
        if (not path and y <= 128) or (path and path[-1][0]-y >= 48):
            break
    return path if len(path) >= 6 else []


def observe(rgb, rows, collision):
    """Substitute visible row observations only. Never synthesize clearance."""
    rows = np.asarray(rows)
    path = trace(rgb)
    points = np.column_stack((np.full(len(rows), 112.), rows))
    valid = np.zeros(len(rows), dtype=bool)
    if path:
        y, x = np.array(path[::-1]).T
        valid = np.min(abs(rows[:, None]-y), axis=1) <= 8
        points[valid, 0] = np.interp(rows[valid], y, x)
    return [collision, points[None], np.where(valid, 12., -12.)[None],
            np.array([[12. if valid.any() else -12.]])]


def steering_mask(outputs, spec, motions):
    """Restrict scored commands to compatible turns, including at first sight."""
    valid = outputs[2][0] > 0
    if not valid.any():
        return np.zeros(len(motions), bool), 0.
    weights = np.asarray(spec["pixel_control"]["point_weights"])[valid]
    offset = np.average((112. - outputs[1][0, valid, 0])/112., weights=weights)
    target = float(np.clip(.78*offset, -.4, .4))
    yaw = motions[:, 1]
    allowed = np.abs(yaw-target) <= .21
    if abs(target) > .115:
        allowed &= yaw*target > 0
    else:
        allowed &= (yaw == 0) | ((yaw*target > 0) & (abs(target) > .08))
    return allowed, target
