"""Overhead observer for the 1280x720 SSAFY mat. No wheel control."""
from math import hypot

import cv2
import numpy as np

from .lap_gates import Lap


def locate(frame, previous=None):
    """Track the contiguous dark chassis. Thin stripes and saturated pads are excluded."""
    if frame.shape != (720, 1280, 3):
        raise ValueError("unexpected overhead camera format")
    small = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)
    mask = cv2.inRange(small, (0, 0, 0), (50, 50, 50))
    mask[:, :55] = mask[:, 553:] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    count, _, stats, centers = cv2.connectedComponentsWithStats(mask)
    options = []
    for index in range(1, count):
        x, y = centers[index]*2
        _, _, width, height, area = stats[index]
        if not (1450 <= area <= 18500 and 30 <= width <= 181 and 26 <= height <= 175):
            continue
        distance = hypot(x-previous[0], y-previous[1]) if previous else 0
        if distance <= 95:
            options.append((distance, -area, round(float(x)), round(float(y))))
    if not options or (previous is None and len(options) != 1):
        return None
    # A diagonal view can disconnect a track from the chassis. Prefer the
    # dominant body to a small, momentarily closer fragment. Keep the same
    # displacement bound and reject ambiguous initial acquisition as before.
    largest = max(-o[1] for o in options)
    return min(o for o in options if -o[1] >= .5 * largest)[2:]
