"""Causal observations from one 2B camera stream, in original camera pixels."""

from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
from math import isfinite

import cv2
import numpy as np

from agv_system.edge import Frame


SIZE = 224
MIN_PIXELS = 150
MAX_GAP_MS = 200
NEAR_ROW = 170
AREA_STEP_TOLERANCE = .02
Pixel = tuple[int, int]


@dataclass(frozen=True)
class PathEvidence:
    """Currently measured samples on a single unambiguous, selected road line."""

    boot_id: str
    frame_id: int
    capture_ms: int
    points_px: tuple[tuple[float, float], ...]


@dataclass(frozen=True)
class AreaCandidate:
    component_id: int
    track_id: int | None
    color: str | None
    possible_colors: tuple[str, ...]
    bounds_px: tuple[int, int, int, int]
    outline_px: tuple[Pixel, ...]
    holes_px: tuple[tuple[Pixel, ...], ...]
    center_px: tuple[float, float]
    visible_ratio: float
    outline_fill: float | None
    clipped_edges: tuple[str, ...]
    boundary: str
    confidence: float
    stable: bool
    motion: str
    area_id: None = None


@dataclass(frozen=True)
class StopCandidate:
    color: str
    center_px: Pixel
    support_rows_px: tuple[int, int]
    support_components: tuple[int, int]
    support_tracks: tuple[int, int]
    confidence: float
    motion: str
    stop_id: None = None


@dataclass(frozen=True)
class Observations:
    boot_id: str
    frame_id: int
    capture_ms: int
    areas: tuple[AreaCandidate, ...]
    stops: tuple[StopCandidate, ...]
    stop_evidence: str
    line_source: str | None


@dataclass
class _Blob:
    color: str | None
    box: tuple[int, int, int, int]  # x, y, width, height
    pixels: np.ndarray  # cropped component mask
    count: int
    center: tuple[float, float]
    purity: float
    alternatives: tuple[str, ...] = ()
    track: int | None = None
    history: tuple[tuple[float, int], ...] = ()
    hits: int = 0
    complete: bool = False


def _blobs(hue, saturation, value):
    pigmented = (saturation >= 74) & (value >= 76)
    masks = (
        (None, (hue <= 19) | (hue >= 174)),
        ("yellow", (hue >= 20) & (hue <= 38)),
        ("green", (hue >= 40) & (hue <= 88)),
        ("blue", (hue >= 96) & (hue <= 117)),
        ("purple", (hue >= 123) & (hue <= 143)),
    )
    for color, mask in masks:
        _, labels, stats, centers = cv2.connectedComponentsWithStats(
            (mask & pigmented).astype(np.uint8), connectivity=8)
        for index in np.flatnonzero(stats[1:, cv2.CC_STAT_AREA] >= MIN_PIXELS) + 1:
            x, y, w, h, count = map(int, stats[index])
            if min(w, h) < 5:
                continue
            pixels = labels[y:y+h, x:x+w] == index
            center = tuple(map(float, centers[index]))
            if color is not None:
                yield _Blob(color, (x, y, w, h), pixels, count, center, 1.0)
                continue
            samples = hue[y:y+h, x:x+w][pixels]
            red = np.mean((samples <= 6) | (samples >= 174))
            orange = np.mean((samples >= 11) & (samples <= 19))
            if red >= .75 and orange <= .10:
                yield _Blob("red", (x, y, w, h), pixels, count, center, float(red))
            elif orange >= .75 and red <= .10:
                yield _Blob("orange", (x, y, w, h), pixels, count, center, float(orange))
            else:
                yield _Blob(None, (x, y, w, h), pixels, count, center, 0., ("red", "orange"))


def _outline(blob):
    x, y, w, h = blob.box
    clipped = tuple(name for name, touches in (
        ("left", x == 0), ("top", y == 0),
        ("right", x + w == SIZE), ("bottom", y + h == SIZE),
    ) if touches)
    contours, tree = cv2.findContours(blob.pixels.astype(np.uint8), cv2.RETR_CCOMP,
                                     cv2.CHAIN_APPROX_SIMPLE)
    outer = max((i for i, node in enumerate(tree[0]) if node[3] < 0),
                key=lambda i: cv2.contourArea(contours[i]))
    hull = cv2.convexHull(contours[outer])
    footprint = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(footprint, hull, 1)
    fill = min(1., blob.count / int(footprint.sum()))

    def points(contour):
        return tuple((int(u) + x, int(v) + y) for u, v in contour[:, 0, :])

    holes = tuple(points(contours[i]) for i, node in enumerate(tree[0]) if node[3] == outer)
    boundary = "clipped" if clipped else "interrupted" if fill < .86 else "visible"
    return points(contours[outer]), holes, clipped, fill, boundary


def _overlaps(a, b):
    # A smaller or incomplete fragment can make the correspondence ambiguous.
    # Check pixel overlap before applying the rules for continuing a track.
    if a.color is None or a.color != b.color:
        return False
    ax, ay, aw, ah = a.box
    bx, by, bw, bh = b.box
    x0, y0, x1, y1 = max(ax, bx), max(ay, by), min(ax+aw, bx+bw), min(ay+ah, by+bh)
    if x0 >= x1 or y0 >= y1:
        return False
    intersection = np.count_nonzero(a.pixels[y0-ay:y1-ay, x0-ax:x1-ax] &
                                    b.pixels[y0-by:y1-by, x0-bx:x1-bx])
    return intersection >= .25 * min(a.count, b.count)


def _motion(history):
    if len(history) < 3:
        return "unknown"
    (y0, n0), (y1, n1), (y2, n2) = history
    first_change = (n1 - n0) / n0
    second_change = (n2 - n1) / n1
    if (y1 > y0 + 1 and y2 > y1 + 1 and y2 - y0 >= 6 and n2 >= n0 * 1.06
            and min(first_change, second_change) >= -AREA_STEP_TOLERANCE):
        return "passing" if y2 >= NEAR_ROW else "approaching"
    if (y1 < y0 - 1 and y2 < y1 - 1 and y0 - y2 >= 6 and n2 <= n0 * .94
            and max(first_change, second_change) <= AREA_STEP_TOLERANCE):
        return "receding"
    return "unknown"


def _path_rows(path):
    try:
        points = sorted((float(y), float(x)) for x, y in path.points_px)
    except (TypeError, ValueError, OverflowError):
        return {}
    if (len(points) < 2
            or any(not (isfinite(x) and isfinite(y) and 0 <= x <= SIZE-1 and 0 <= y <= SIZE-1)
                   for y, x in points)
            or any(ya == yb for (ya, _), (yb, _) in zip(points, points[1:]))):
        return {}
    return {y: round(xa + (xb-xa) * (y-ya) / (yb-ya))
            for (ya, xa), (yb, xb) in zip(points, points[1:]) if yb - ya <= 16
            for y in range(int(np.ceil(ya)), int(yb) + 1)}


def _local_line(dark):
    # A camera-only candidate needs one continuous, interior ink run connected
    # to the near image. Stop at a gap, edge, implausible width or competing stripe.
    edges = np.diff(np.pad(dark.astype(np.int8), ((0, 0), (1, 1))), axis=1)
    rows = {}
    prior_x = None
    for y in range(216, 29, -1):
        starts, ends = np.flatnonzero(edges[y] == 1), np.flatnonzero(edges[y] == -1)
        lengths = ends - starts
        runs = [(int(start), int(end)) for start, end, width in zip(starts, ends, lengths)
                if 4 <= width <= 45 and start > 1 and end < SIZE-1]
        if len(runs) > 1:
            return {}
        if not runs:
            break
        start, end = runs[0]
        x = (start + end - 1) // 2
        if prior_x is not None and abs(x - prior_x) > 4:
            break
        rows[y], prior_x = x, x
    return rows if len(rows) >= 24 else {}


def _flanks(blob, y, x):
    bx, by, _, h = blob.box
    if not by <= y < by + h:
        return 0
    cols = np.flatnonzero(blob.pixels[y-by])
    if len(cols) < 5:
        return 0
    if 2 <= x - (bx + cols[-1]) <= 20:
        return -1
    if 2 <= bx + cols[0] - x <= 20:
        return 1
    return 0


def _stop_support(blobs, areas, path_rows, dark):
    eligible = [i for i, a in enumerate(areas) if a.stable]
    if len(eligible) < 2:
        return
    pairs = defaultdict(list)
    for y, x in path_rows.items():
        if not dark[y, x]:
            continue
        flanks = [(i, _flanks(blobs[i], y, x)) for i in eligible]
        aligned = [(a, b) if sa == -1 else (b, a)
                   for (a, sa), (b, sb) in combinations(flanks, 2)
                   if sa * sb == -1 and areas[a].color == areas[b].color]
        if len(aligned) == 1:
            pairs[aligned[0]].append(y)
    for pair, rows in pairs.items():
        rows.sort()
        # A broken support window may contain an occlusion or competing flanks.
        if len(rows) >= 12 and rows[-1] - rows[0] + 1 == len(rows):
            yield pair, rows


class AreaObserver:
    """Call serially for each new frame. Create a fresh observer per boot/stream."""

    def __init__(self):
        self._last_frame = None
        self._previous = []
        self._stop_history = {}
        self._next_track = 1

    def observe(self, frame: Frame, path: PathEvidence | None = None) -> Observations:
        if (not isinstance(frame.boot_id, str) or not frame.boot_id
                or type(frame.frame_id) is not int or frame.frame_id < 0
                or type(frame.capture_ms) is not int or frame.capture_ms < 0):
            raise ValueError("invalid frame identity")
        key = frame.boot_id, frame.frame_id, frame.capture_ms
        previous, stop_history = self._previous, self._stop_history
        if self._last_frame is not None:
            boot, number, stamp = self._last_frame
            if frame.boot_id != boot or frame.frame_id <= number or frame.capture_ms <= stamp:
                raise ValueError("expected a newer frame of the same boot")
            if frame.capture_ms - stamp > MAX_GAP_MS:
                previous, stop_history = [], {}

        hue, saturation, value = cv2.split(cv2.cvtColor(frame.bgr, cv2.COLOR_BGR2HSV))
        blobs = list(_blobs(hue, saturation, value))
        outlines = [_outline(blob) for blob in blobs]
        follows, precedes = defaultdict(list), defaultdict(list)
        for i, (blob, outline) in enumerate(zip(blobs, outlines)):
            blob.complete = outline[-1] == "visible"
            for j, old in enumerate(previous):
                if _overlaps(blob, old):
                    follows[i].append(j)
                    precedes[j].append(i)

        areas = []
        for i, (blob, outline) in enumerate(zip(blobs, outlines)):
            polygon, holes, clipped, fill, boundary = outline
            if blob.complete and blob.color is not None:
                matches = follows[i]
                old = previous[matches[0]] if len(matches) == 1 and len(precedes[matches[0]]) == 1 else None
                if (old is not None and old.complete
                        and 2 * min(blob.count, old.count) >= max(blob.count, old.count)):
                    blob.track, blob.history, blob.hits = old.track, old.history, old.hits
                else:
                    blob.track = self._next_track
                    self._next_track += 1
                blob.hits = min(3, blob.hits + 1)
                blob.history = (*blob.history[-2:], (blob.center[1], blob.count))
            confidence = (.25 + .20 * min(1., blob.count / 800) + .20 * fill
                          + .20 * blob.purity + .15 * blob.hits / 3)
            if blob.color is None or not blob.complete:
                confidence = min(confidence, .55)
            x, y, w, h = blob.box
            areas.append(AreaCandidate(
                i, blob.track, blob.color, blob.alternatives, (x, y, x+w-1, y+h-1),
                polygon, holes, blob.center, blob.count / SIZE**2, None if clipped else fill,
                clipped, boundary, confidence, blob.hits == 3, _motion(blob.history)))

        dark = (value <= 115) & (saturation <= 60)
        rows, line_source = {}, None
        if path is None:
            if sum(a.stable for a in areas) >= 2:
                rows = _local_line(dark)
            evidence = "no_supported_point" if rows else "local_line_unavailable"
            line_source = "local_ink" if rows else None
        elif (path.boot_id, path.frame_id, path.capture_ms) != key:
            evidence = "path_frame_mismatch"
        else:
            rows = _path_rows(path)
            evidence = "no_supported_point" if rows else "path_invalid"
            line_source = "selected_path" if rows else None

        stops, current_stops = [], {}
        for (left, right), support in _stop_support(blobs, areas, rows, dark):
            a, b = areas[left], areas[right]
            tracks = (a.track_id, b.track_id)
            y = support[len(support) // 2]
            history_key = (line_source, tracks)
            history = (*stop_history.get(history_key, ())[-2:], (y, blobs[left].count + blobs[right].count))
            current_stops[history_key] = history
            confidence = min(a.confidence, b.confidence)
            if line_source == "local_ink":
                confidence = min(.75, confidence)
            stops.append(StopCandidate(a.color, (rows[y], y), (support[0], support[-1]),
                                       (left, right), tracks, confidence, _motion(history)))
        self._last_frame, self._previous, self._stop_history = key, blobs, current_stops
        return Observations(*key, tuple(areas), tuple(stops), "observed" if stops else evidence,
                            line_source)
