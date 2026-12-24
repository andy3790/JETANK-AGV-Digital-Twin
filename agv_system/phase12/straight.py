"""PC-only overhead measurements of the two track edges and exposed tape."""
from math import atan, degrees
from statistics import median

import cv2
import numpy as np


def scan(frame, point):
    if frame.shape != (720, 1280, 3):
        raise ValueError("expected 720p")
    # Only the outer green-to-purple corridor. Dark neutral rubber and ink.
    mask = cv2.inRange(frame[135:550, 135:440], (0, 0, 0), (40, 40, 40))
    # Exclude the dark carpet outside the slanted left border of the mat.
    y = np.arange(135, 550)
    mask[np.arange(135, 440)[None, :] < (198 - .15*y[:, None])] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    left = np.argmax(mask, axis=1) + 135
    right = 439 - np.argmax(mask[:, ::-1], axis=1)
    width, mid = right-left+1, (right+left)*.5
    line = None
    if point and point[0] > 540:
        # The inner detour shares the same rows. Use only the first run of ink.
        columns = np.arange(135, 440)[None, :]
        end = np.argmax((mask == 0) & (columns >= left[:, None]), axis=1) + 135
        main = (left+end-1)*.5
        valid = ((y >= 308) & (y <= 414) & (left >= 240) & (left < 314)
                 & (end-left >= 12) & (end-left <= 36))
        if valid.sum() >= 84:
            fit = np.polyfit(y[valid]-360., main[valid], 1)
            if abs(fit[0]) < .22 and np.std(main[valid]-np.polyval(fit, y[valid]-360)) < 2:
                line = [round(float(v), 4) for v in fit]
    axle = None
    if point is None or (point[0] <= 360 and 190 <= point[1] <= 485):
        wide = ((width >= 177) & (width <= 221)
                & ((abs(y-point[1]) < 119) if point else True)
                & ((mask > 0).sum(axis=1) >= 88))
        if wide.sum() >= 88:
            cy = float(np.median(y[wide]))
            valid = wide & (abs(y-cy) <= 39)
            if valid.sum() >= 66:
                fit = np.polyfit(y[valid]-cy, mid[valid], 1)
                valid &= abs(mid-np.polyval(fit, y-cy)) <= 5.
                if valid.sum() < 58:
                    return line, None
                fit = np.polyfit(y[valid]-cy, mid[valid], 1)
                scatter = np.std(mid[valid]-np.polyval(fit, y[valid]-cy))
                if scatter <= 3. and abs(fit[0]) <= .40:
                    axle = [round(float(v), 3) for v in
                            (fit[1], cy, degrees(atan(fit[0])), np.median(width[valid]), scatter)]
    return line, axle


def orange_heading(frame, point):
    """Visible lower edge of a track on the horizontal upper straight."""
    if not point or not (450 < point[0] < 795 and point[1] < 120):
        return None
    x = int(point[0])
    image = frame[:207, x-60:x+61]
    mask = cv2.inRange(image, (0, 0, 0), (41, 41, 41))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    ys = 206-np.argmax(mask[::-1], axis=0)
    xs = np.arange(-60, 61)
    ok = (ys > 101) & (ys < 197)
    if ok.sum() < 82:
        return None
    fit = np.polyfit(xs[ok], ys[ok], 1)
    ok &= abs(ys-np.polyval(fit, xs)) <= 4.
    if ok.sum() < 77:
        return None
    slope, intercept = np.polyfit(xs[ok], ys[ok], 1)
    return [x, round(float(intercept), 2), round(degrees(atan(slope)), 2)]


def offsets(samples):
    """Signed distance in overhead x pixels. No interpolation across occlusion."""
    ink = [r[2] for r in samples if r[2]]
    tracks = [r[3] for r in samples if r[3] and 340 <= r[3][1] <= 410]
    if len(ink) < 5 or len(tracks) < 3:
        return None
    slope, center = map(median, zip(*ink))
    values = [x-center-slope*(y-360.) for x, y, *_ in tracks]
    return dict(samples=len(values), ink=len(ink), center_px=round(center, 2),
                median_px=round(median(values), 2), max_abs_px=round(max(map(abs, values)), 2))
