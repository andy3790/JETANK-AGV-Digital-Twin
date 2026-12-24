"""Bounded, image-only fork experiment, separate from the single-leg executor."""

from dataclasses import dataclass
from math import isfinite

import cv2
import numpy as np

from agv_system.edge import Frame, Steering


@dataclass(frozen=True)
class Branch:
    direction: str
    points_px: tuple[tuple[float, int], ...]

    @property
    def x(self):
        return self.points_px[1][0]


@dataclass(frozen=True)
class Selection:
    phase: str
    reason: str
    candidates: tuple[Branch, ...] = ()
    selected: Branch | None = None
    preview_pwm: tuple[float, float] = (0., 0.)


def _ink(frame):
    return cv2.inRange(cv2.cvtColor(frame.bgr, cv2.COLOR_BGR2HSV), (0, 0, 0), (179, 84, 109))


def _bands(row):
    edges = np.flatnonzero(np.diff(np.r_[False, row != 0, False]))
    return [(int(a), int(b)) for a, b in edges.reshape(-1, 2) if b - a >= 4]


def competing_lines(frame: Frame) -> bool:
    """Conservative veto. A FOLLOW_LINE leg has no authority to choose a fork."""
    ink = _ink(frame)
    hits = 0
    for y in range(216, 47, -8):
        multiple = sum(1 for a, b in _bands(ink[y]) if a > 0 and b < 224) > 1
        hits = hits + 1 if multiple else 0
        if hits >= 2:
            return True
    return False


def _center(band):
    return (band[0] + band[1] - 1) / 2


def _measure(frame):
    ink = _ink(frame)
    # Entry must be nearly aligned. Only accept one centred, bounded stem.
    stem = []
    for y in (216, 208, 200):
        near = [band for band in _bands(ink[y]) if abs(_center(band) - 111.5) <= 34]
        if len(near) != 1 or near[0][1] - near[0][0] > 42:
            return None
        stem.append(_center(near[0]))
    if max(stem) - min(stem) > 3:
        return None
    # Test connectivity below the preview, so a remote merge cannot join
    # otherwise unrelated stripes. Require measured samples on all three rows.
    _, labels = cv2.connectedComponents(ink[72:217])
    origin = labels[-1, round(stem[0])]
    if any(labels[y-72, round(x)] != origin for x, y in zip(stem, (216, 208, 200))):
        return None
    _, preview = cv2.connectedComponents(ink[56:73])
    rows = []
    for y in (72, 64, 56):
        runs = _bands(ink[y])
        bands = [(a, b) for a, b in runs if a > 0 and b < 224]
        if (not 1 <= len(bands) <= 3 or any(b-a > 44 for a, b in bands)
                or rows and len(bands) != len(rows[0])):
            return None
        # Discard a clipped background only if it does not touch this stem.
        if y == 72 and any((labels[0, round(_center(b))] == origin) != (b in bands)
                           for b in runs):
            return None
        ids = [preview[y-56, round(_center(b))] for b in bands]
        if y == 72:
            outgoing = ids
        if len(set(ids)) != len(bands) or ids != outgoing:
            return None
        if rows and any(min(b, d) <= max(a, c) for (a, b), (c, d) in zip(bands, rows[-1])):
            return None
        rows.append(bands)
    branches = []
    for trace in zip(*rows):
        points = tuple((_center(b), y) for b, y in zip(trace, (72, 64, 56)))
        dx = points[1][0] - stem[1]
        direction = ("LEFT" if dx <= -24 else "RIGHT" if dx >= 24 else
                     "STRAIGHT" if abs(dx) <= 12 else "UNCERTAIN")
        branches.append(Branch(direction, points))
    return stem[1], tuple(branches), ink


class JunctionSelector:
    """One explicit instruction per entry. Only previews steering, never writes PWM."""

    def __init__(self, command: str | None):
        self._command = command
        self._last = self._start = self._terminal = None
        self._previous = ()
        self._selected = None
        self._recovery = 0
        self._previewed = False

    def _abort(self, reason, branches=()):
        self._terminal = Selection("ABORTED", reason, branches)
        return self._terminal

    def step(self, frame: Frame, now_ms: int, lane: Steering) -> Selection:
        if self._terminal:
            return self._terminal
        if not self._command:
            return self._abort("NO_COMMAND")
        if self._command not in ("LEFT", "STRAIGHT", "RIGHT"):
            return self._abort("UNSUPPORTED_DIRECTION")
        if (not isinstance(frame, Frame) or not frame.boot_id
                or type(frame.frame_id) is not int or frame.frame_id < 0
                or type(frame.capture_ms) is not int or frame.capture_ms < 0
                or not 0 <= now_ms - frame.capture_ms < 200):
            return self._abort("STALE_FRAME")
        if self._last:
            boot, number, capture, now = self._last
            if (boot != frame.boot_id or frame.frame_id <= number or now_ms < now
                    or not 0 < frame.capture_ms - capture < 200):
                return self._abort("DISCONTINUITY")
        else:
            self._start = frame.capture_ms
        self._last = frame.boot_id, frame.frame_id, frame.capture_ms, now_ms
        if now_ms - self._start >= 1500:
            return self._abort("JUNCTION_TIMEOUT")
        if not isinstance(lane, Steering) or lane.path_ok is not True:
            return self._abort("TRACK_LOST")
        measured = _measure(frame)
        if measured is None:
            return self._abort("AMBIGUOUS_GEOMETRY")
        stem, branches, ink = measured
        if len(branches) == 1:
            return self._recover(branches[0], stem, ink, lane)
        names = [b.direction for b in branches]
        if self._recovery or "UNCERTAIN" in names or len(set(names)) != len(names):
            return self._abort("AMBIGUOUS_BRANCH", branches)
        if self._command not in names:
            return self._abort("UNSUPPORTED_DIRECTION", branches)
        if self._previous:
            if (names != [b.direction for b in self._previous]
                    or any(abs(b.x - old.x) > 15 for b, old in zip(branches, self._previous))):
                return self._abort("CANDIDATES_CHANGED", branches)
        else:
            self._previous = branches
            return Selection("ENTRY", "FORK_VISIBLE", branches)
        self._previous = branches
        if not self._selected:
            self._selected = branches[names.index(self._command)]
            return Selection("CONFIRMED", "STABLE_BRANCHES", branches)
        if not _valid_lane(lane):
            return self._abort("NO_BASE_STEERING")
        self._selected = branches[names.index(self._command)]
        self._previewed = True
        turn = max(-1., min(1., (stem - self._selected.x) / 64))
        outer = min(.18, max(lane.pwm))
        inner = outer * (1 - abs(turn))
        pwm = (inner, outer) if turn >= 0 else (outer, inner)
        return Selection("SELECTED", "DIRECTED_LINE", branches, self._selected, pwm)

    def _recover(self, line, stem, ink, lane):
        if self._selected is None or not _valid_lane(lane):
            return self._abort("FORK_NOT_TRAVERSED")
        if not self._recovery:
            # Confirmation alone is insufficient. The selected line must
            # actually have produced a preview, and still be the closest one.
            if not self._previewed:
                return self._abort("NOT_SELECTED")
            distance = abs(line.x - self._selected.x)
            if any(abs(line.x - b.x) <= distance + 6 for b in self._previous if b != self._selected):
                return self._abort("WRONG_EXIT")
        if (abs(line.x - self._selected.x) > 20 or abs(stem - 111.5) > 12
                or any(len(_bands(ink[y])) != 1 for y in range(80, 217, 8))):
            return self._abort("EXIT_UNCERTAIN")
        self._selected = line
        self._recovery += 1
        if self._recovery >= 3:
            if abs(line.x - 111.5) > 12:
                return self._abort("OFF_CENTER")
            self._terminal = Selection("REACQUIRED", "MAINLINE", (line,), line)
            return self._terminal
        return Selection("REACQUIRING", "CHECK_EXIT", (line,), line)


def _valid_lane(lane):
    return (isinstance(lane.pwm, tuple) and len(lane.pwm) == 2
            and all(type(v) in (int, float) and isfinite(v) for v in lane.pwm)
            and 0 < max(lane.pwm) <= 1)
