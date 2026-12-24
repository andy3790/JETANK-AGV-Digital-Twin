"""Yellow fork geometry used for generating and scoring simulation trials."""
import math
import numpy as np


class PathArc:
    def __init__(self, points, closed):
        self.p = np.asarray(points, dtype=float)
        self.a = self.p if closed else self.p[:-1]
        self.d = np.roll(self.p, -1, axis=0) - self.p if closed else np.diff(self.p, axis=0)
        self.ds = np.linalg.norm(self.d, axis=1)
        self.cumulative = np.r_[0.0, np.cumsum(self.ds)]
        self.length = self.cumulative[-1]
        self.closed = closed

    def at(self, s):
        s = np.asarray(s)
        s = s % self.length if self.closed else np.clip(s, 0, self.length)
        i = np.minimum(np.searchsorted(self.cumulative[1:], s, side='right'), len(self.d) - 1)
        t = (s - self.cumulative[i]) / np.maximum(self.ds[i], 1e-10)
        return self.a[i] + t[..., None] * self.d[i]

    def tangent(self, s, span=0.02):
        d = self.at(s + span) - self.at(s - span)
        return d / np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-10)

    def nearest(self, xy):
        diff = np.asarray(xy) - self.a
        t = np.clip((diff * self.d).sum(axis=-1) / np.maximum(self.ds ** 2, 1e-10), 0, 1)
        e = np.linalg.norm(diff - t[:, None] * self.d, axis=1)
        i = int(np.argmin(e))
        return (float(self.cumulative[i] + t[i] * self.ds[i]), float(e[i]))


def routes(layout):
    m = layout['reference_map']
    return (PathArc(m['outer_points'], True), PathArc(m['branches'][1], False))


def arc_for_direction(outer, branch, sign):
    # Find the yellow-side arc, independent of the indexing of the photograph.
    top = outer.nearest(branch.p[0])[0]
    bottom = outer.nearest(branch.p[-1])[0]
    if (bottom - top) * sign % outer.length < outer.length / 2:
        return (top, bottom, 1)
    return (bottom, top, -1)


def scenario(layout, kind, reverse, variant, split):
    outer, branch = routes(layout)
    sign = -1 if reverse else 1
    start, end, bsign = arc_for_direction(outer, branch, sign)
    length = sign * (end - start) % outer.length
    if split == 'dev':
        offsets = [(0.0, 0.0, 0.0), (0.015, -0.008, 0.08), (-0.015, 0.006, -0.09)]
    elif split == "audit":
        offsets = [(-.010,.004,-.030),(.019,-.003,.055),(.002,.008,-.075)]
    else:
        offsets = [(0.005, -0.005, 0.045), (-0.018, 0.008, -0.065), (0.023, -0.004, 0.075)]
    phase, lateral, angle = offsets[variant]
    if kind == 'outer':
        s = start - sign * (0.17 + phase)
        ref = outer.at(s)
        tangent = outer.tangent(s) * sign
        arcs = [start + sign * length * f for f in (0.24, 0.73)] + [end + sign * 0.07, end + sign * 0.15]
        # At the two lobes the target black lines are physically separated.
        bounds = [0.035, 0.035, 0.04, 0.035]
    elif kind in ("merge", "tip"):
        remain = [0.195, 0.14, 0.094][variant] + phase if kind == "merge" else [0.025,0.005,0.0][variant]
        s = branch.length - remain if bsign == 1 else remain
        ref = branch.at(s)
        tangent = branch.tangent(s, 0.018) * bsign
        arcs = [end + sign * 0.045, end + sign * 0.105, end + sign * 0.175]
        bounds = [0.052, 0.041, 0.035]
    else:
        raise ValueError(kind)
    normal = np.array([-tangent[1], tangent[0]])
    body = ref + lateral * normal
    pose = dict(x=float(body[0]), y=float(body[1]), yaw=math.atan2(tangent[1], tangent[0]) + angle)
    return (pose, [(outer.at(q), outer.tangent(q) * sign, r) for q, r in zip(arcs, bounds)])


class Checkpoints:
    def __init__(self, checkpoints):
        self.targets = checkpoints
        self.times = []
        self.closest = [None] * len(checkpoints)
    def update(self, pose, time):
        if len(self.times) == len(self.targets):
            return True
        i = len(self.times)
        target, tangent, r = self.targets[i]
        delta = np.array([pose['x'], pose['y']]) - target
        along = float(delta @ tangent)
        dist = float(np.linalg.norm(delta))
        heading = np.array([math.cos(pose['yaw']), math.sin(pose['yaw'])])
        self.closest[i] = dist if self.closest[i] is None else min(self.closest[i], dist)
        if -0.007 <= along <= 0.028 and dist <= r and (heading @ tangent >= 0.7):
            self.times.append(time)
        return len(self.times) == len(self.targets)
