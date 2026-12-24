"""Conservative one-shot corrections from previously observed mat markings."""

from collections import deque
from dataclasses import dataclass
import math

import cv2
import numpy as np

from ..geometry import pixels_to_body
from ._drive import compose, wrap


# OpenCV hue bins. A logged name is a proposal, never a position or an ID.
_HUES = {"red": (-9, 9), "orange": (10, 21), "yellow": (22, 36),
         "green": (47, 85), "blue": (94, 116), "purple": (118, 149)}


def _edge(bgr, color):
    """Fit the far transverse edge of a patch split by the dark lane."""
    h, s, v = cv2.split(cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV))
    lo, hi = _HUES[color]
    hue = (h <= hi) | (h >= 180 + lo) if lo < 0 else (h >= lo) & (h <= hi)
    mask = (hue & (s >= 75) & (v >= 60)).astype(np.uint8)
    _, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
    parts = np.flatnonzero(stats[1:, cv2.CC_STAT_AREA] >= 350) + 1
    if len(parts) != 2:
        return None
    left, right = sorted(parts, key=lambda i: centers[i, 0])
    a, b = stats[left], stats[right]
    if (min(a[1], b[1]) < 6 or min(a[0], b[0]) < 3
            or max(a[0] + a[2], b[0] + b[2]) > 221
            or min(a[3], b[3]) < 30 or abs(a[1] - b[1]) > 30
            or not (centers[left, 0] < 111.5 < centers[right, 0])):
        return None

    # The image bottom may crop the near edge. Discard the curved side
    # outlines after projection and use only the central part of the far edge.
    patch = (labels == left) | (labels == right)
    u = np.flatnonzero(patch.any(axis=0))
    uv = np.column_stack((u, patch[:, u].argmax(axis=0)))
    ground, ok = pixels_to_body(uv)
    if not ok.all():
        return None
    x, y = ground.T
    low, high = np.percentile(y, (5, 95))
    center, width = (low + high) / 2, high - low
    if not 0.08 <= width <= 0.22:
        return None
    inside = np.abs(y - center) <= width * 0.36
    if inside.sum() < 25 or np.ptp(y[inside]) < width * 0.55:
        return None
    slope, distance = np.polyfit(y[inside] - center, x[inside], 1)
    residual = np.abs(x[inside] - distance - slope * (y[inside] - center))
    if np.percentile(residual, 85) > 0.006 or abs(slope) > 0.4:
        return None
    return (float(distance), float(center), -math.atan(slope)), float(width)


@dataclass(frozen=True)
class _Observation:
    frame: int
    time: float
    color: str
    position: tuple
    width: float
    heading: float
    travel: float

    def compare(self, other):
        return dict(anchor_frame=self.frame,
                    distance_W=math.dist(self.position[:2], other.position[:2]),
                    heading_rad=wrap(self.heading - other.heading),
                    normal_rad=wrap(self.position[2] - other.position[2]),
                    width_ratio=other.width / self.width)


def _compatible(diff):
    return (diff["distance_W"] <= 0.10 and abs(diff["heading_rad"]) <= 0.35
            and abs(diff["normal_rad"]) <= 0.25 and 0.8 <= diff["width_ratio"] <= 1.2)


class Landmarks:
    def __init__(self):
        self.anchors = []
        self.last_match = {}
        self.recent = deque(maxlen=3)
        self.travel = 0.0
        self.last_color = self.last_time = None
        self.decided = False

    def observe(self, frame, pose, step, reliable):
        self.travel += math.hypot(*step[:2])
        color, now = frame["landmark"], frame["capture_mono_s"]
        if not isinstance(color, str) or color not in _HUES:
            self.recent.clear()
            return pose, dict(decision="no_label")
        if color != self.last_color or now - self.last_time > 1.0:
            self.decided = False
            self.recent.clear()
        self.last_time, self.last_color = now, color
        if self.decided:
            return pose, dict(decision="same_visit", color=color)
        if not reliable or step[0] <= 0.0002:
            self.recent.clear()
            return pose, dict(decision="weak_or_not_forward", color=color)
        edge = _edge(frame["bgr"], color)
        if edge is None:
            self.recent.clear()
            return pose, dict(decision="no_edge", color=color)
        local, width = edge
        obs = _Observation(frame["frame_id"], now, color, compose(pose, local),
                           width, pose[2], self.travel)
        if self.recent and self.recent[-1].frame + 1 != obs.frame:
            self.recent.clear()
        self.recent.append(obs)
        info = dict(color=color, width_W=width, edge_body=local, edge_world=obs.position,
                    support_frames=[r.frame for r in self.recent])
        if len(self.recent) < 3:
            return pose, dict(info, decision="pending")
        for previous in self.recent:
            d = previous.compare(obs)
            if (d["distance_W"] > 0.012 or abs(d["normal_rad"]) > 0.10
                    or not 0.90 <= d["width_ratio"] <= 1.10):
                return pose, dict(info, decision="unstable")

        self.decided = True
        candidates = [a for a in self.anchors if a.color == color]
        comparisons = [a.compare(obs) for a in candidates]
        info["comparisons"] = comparisons
        if not candidates or all(d["distance_W"] > 0.20 for d in comparisons):
            self.anchors.append(obs)
            return pose, dict(info, decision="new_anchor")
        matches = [(a, d) for a, d in zip(candidates, comparisons) if _compatible(d)]
        if len(matches) != 1:
            return pose, dict(info, decision="ambiguous" if matches else "incompatible")
        anchor, diff = matches[0]
        # A transient colour switch must not reapply a correction against an
        # old anchor while still crossing the same physical marking.
        previous = self.last_match.get(anchor.frame, anchor)
        if now - previous.time < 2.0 or self.travel - previous.travel < 0.35:
            return pose, dict(info, decision="too_recent")
        self.last_match[anchor.frame] = obs

        # Rotate the observed lever arm before computing the translation.
        # Only the present pose changes. Never back-fill a past trajectory.
        da = max(-0.08, min(0.08, 0.5 * diff["normal_rad"]))
        heading = wrap(pose[2] + da)
        edge_after = compose((pose[0], pose[1], heading), local)
        dx = anchor.position[0] - edge_after[0]
        dy = anchor.position[1] - edge_after[1]
        gain = 0.03 / max(0.06, math.hypot(dx, dy))
        corrected = (pose[0] + gain * dx, pose[1] + gain * dy, heading)
        return corrected, dict(info, decision="corrected", anchor_frame=anchor.frame,
                               correction=[gain * dx, gain * dy, da])
