"""Shared finite constant-curvature paths used by labels and controller."""
import math
import numpy as np


def curvatures(spec):
    k = math.radians(spec["paths"]["turn_deg"]) / spec["paths"]["distance_m"]
    return (k, 0.0, -k)


def arc(k, distances):
    s = np.asarray(distances, dtype=np.float64)
    if abs(k) < 1e-10:
        return np.stack((s, np.zeros_like(s), np.zeros_like(s)), axis=-1)
    return np.stack((np.sin(k * s) / k, (1 - np.cos(k * s)) / k, k * s), axis=-1)


def samples(spec, direction):
    n = max(2, int(math.ceil(spec["paths"]["distance_m"] / spec["paths"]["step_m"])))
    return arc(curvatures(spec)[direction], np.linspace(0, spec["paths"]["distance_m"], n + 1))


def sweep_margin(spec, direction=0):
    n = len(samples(spec, 0)) - 1
    r = math.hypot(spec["robot"]["length_m"], spec["robot"]["width_m"]) / 2
    yaw = abs(curvatures(spec)[direction] * spec["paths"]["distance_m"])
    return spec["robot"]["clearance_margin_m"] + (spec["paths"]["distance_m"] + yaw * r) / n / 2


def inside_sweep(xy, spec, direction):
    xy = np.asarray(xy)
    result = np.zeros(len(xy), dtype=bool)
    margin = sweep_margin(spec, direction)
    for x, y, yaw in samples(spec, direction):
        d = xy - [x, y]
        a = d[:, 0] * math.cos(yaw) + d[:, 1] * math.sin(yaw)
        b = -d[:, 0] * math.sin(yaw) + d[:, 1] * math.cos(yaw)
        result |= (abs(a) <= spec["robot"]["length_m"] / 2 + margin) & (abs(b) <= spec["robot"]["width_m"] / 2 + margin)
    return result


def new_swept_ground(spec, direction):
    step = spec["observability"]["grid_m"]
    reach = spec["paths"]["distance_m"] + math.hypot(spec["robot"]["length_m"], spec["robot"]["width_m"])
    x, y = np.meshgrid(np.arange(-reach, reach + step / 2, step), np.arange(-reach, reach + step / 2, step))
    xy = np.stack((x.ravel(), y.ravel()), axis=-1)
    initial = (abs(xy[:, 0]) <= spec["robot"]["length_m"] / 2 + sweep_margin(spec, direction)) & (abs(xy[:, 1]) <= spec["robot"]["width_m"] / 2 + sweep_margin(spec, direction))
    return xy[inside_sweep(xy, spec, direction) & ~initial]


def world_to_body(points, pose):
    q = np.asarray(points, dtype=np.float64)[:, :2] - [pose["x"], pose["y"]]
    c, s = math.cos(pose["yaw"]), math.sin(pose["yaw"])
    return np.stack((q[:, 0] * c + q[:, 1] * s, -q[:, 0] * s + q[:, 1] * c), axis=-1)
