"""Measure the fixed mat's printed pad centres before departure, PC only."""
from statistics import median

import cv2
import numpy as np

from .course import STOPS

# Windows isolate the two warm patches and keep black tape out of the mask.
REGIONS = {
    "orange": (490, 0, 725, 153, 5, 33),
    "green": (170, 87, 420, 273, 44, 96),
    "purple": (132, 337, 398, 560, 118, 155),
    "blue": (295, 480, 573, 720, 91, 117),
    "red": (660, 470, 950, 720, 0, 21),
}


def detect(frame):
    if frame.shape != (720, 1280, 3):
        raise ValueError("unexpected overhead camera format")
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    found = {}
    for key, (x, y, u, v, lo, hi) in REGIONS.items():
        roi = hsv[y:v, x:u]
        mask = cv2.inRange(roi, (lo, 55, 55), (hi, 255, 255))
        if key == "red":
            mask |= cv2.inRange(roi, (169, 70, 55), (179, 255, 255))
        yy, xx = np.nonzero(mask)
        if len(xx) < 5300:
            continue
        x1, x2 = np.percentile(xx, (1, 99))
        y1, y2 = np.percentile(yy, (1, 99))
        if not (88 <= x2-x1 <= 193 and 62 <= y2-y1 <= 178
                and len(xx) > .48*(x2-x1)*(y2-y1)):
            continue
        pt = [int(round(x+(x1+x2)/2)), int(round(y+(y1+y2)/2))]
        l, t, r, b = STOPS[key][2]
        if not (l+14 <= pt[0] <= r-14 and t+14 <= pt[1] <= b-14):
            continue
        found[key] = pt
    return found


def stable(samples):
    """Never use a single frame or a moving patch as a goal."""
    if len(samples) < 5:
        return {}
    result = {}
    for key in REGIONS:
        if all(key in s for s in samples):
            axes = list(zip(*(s[key] for s in samples)))
            if all(max(a)-min(a) <= 5 for a in axes):
                result[key] = [int(median(a)) for a in axes]
    return result
