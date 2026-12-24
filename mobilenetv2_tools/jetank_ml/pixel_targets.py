"""Fixed image-row targets on one continuous projected route branch.

Only the simulator's label builder uses world geometry. Training and control
consume image coordinates, without camera-to-body offsets or metric conversion.
"""
import numpy as np

from .camera import project, visible


def row_targets(path, cam, transform, rows):
    """Return up to three ground points, independent of route storage direction.

    Seed at the lowest available image row, nearest the image centre. Follow
    that branch upward through successive rows, stopping at the image boundary.
    Occlusion is checked separately, so a hidden near point cannot cause a jump
    onto an unrelated visible branch. Points never depend on body heading.
    """
    path = np.asarray(path, dtype=float)[:, :2]
    dense = []
    for a, b in zip(path, np.roll(path, -1, axis=0)):
        count = max(1, int(np.ceil(np.linalg.norm(b - a) / .001)))
        dense.append(a + np.arange(count)[:, None] / count * (b - a))
    xy = np.concatenate(dense)
    world = np.c_[xy, np.full(len(xy), .003)]
    uv, inside, _ = project(world, cam, transform)
    events = [[] for _ in rows]
    n = len(world)
    for slot, row in enumerate(rows):
        following = np.roll(uv, -1, axis=0)
        dy = following[:, 1] - uv[:, 1]
        crossing = ((uv[:, 1] <= row) & (following[:, 1] > row)) | ((following[:, 1] <= row) & (uv[:, 1] > row))
        for i in np.flatnonzero(crossing):
            j = (i + 1) % n
            # A valid crossing can lie just inside a segment with one endpoint out.
            lo, hi = 0., 1.
            for _ in range(18):
                t = (lo + hi) / 2
                p = world[i] + t * (world[j] - world[i])
                q, ok, _ = project([p], cam, transform)
                if (q[0, 1] < row) == (dy[i] > 0):
                    lo = t
                else:
                    hi = t
            if ok[0] and abs(q[0, 1] - row) < .01:
                events[slot].append((i + t, p, q[0], -1 if dy[i] > 0 else 1))
    points = [None] * len(rows)
    for seed_slot, candidates in enumerate(events):
        if candidates:
            seed = min(candidates, key=lambda e: (abs(e[2][0] - cam["width"] / 2), e[2][0]))
            break
    else:
        return points
    points[seed_slot] = seed[1]
    start, direction = seed[0], seed[3]
    # Only crossings before the first exit belong to this visible image segment.
    steps = ((np.arange(n) - start) * direction) % n
    exits = steps[~inside]
    limit = float(exits.min()) if len(exits) else float(n)
    previous = 0.
    for slot in range(seed_slot + 1, len(rows)):
        following = [(((e[0] - start) * direction) % n, e) for e in events[slot]]
        following = [(s, e) for s, e in following if previous < s < limit]
        if not following:
            break
        previous, event = min(following, key=lambda item: item[0])
        points[slot] = event[1]
    return points


def pixel_route_labels(path, cam, transform, depth, semantic, spec):
    points = row_targets(path, cam, transform, spec["waypoint_rows_px"])
    pixels, masks, reasons = [None] * 3, [False] * 3, ["no_route_at_row"] * 3
    for i, point in enumerate(points):
        if point is None:
            continue
        seen, uv, reason = visible([point], cam, transform, depth, semantic, [1],
                                   spec["observability"]["depth_tolerance_m"], with_reasons=True)
        masks[i], reasons[i] = bool(seen[0]), reason[0]
        if seen[0]:
            pixels[i] = [float(uv[0, 0]), float(spec["waypoint_rows_px"][i])]
    return pixels, masks, reasons
