"""Score a recorded circuit from independent PC positions and the Jetson return trace."""
import argparse
from collections import Counter
import json
from math import hypot
from pathlib import Path
from statistics import median
from .lap import Lap
from .field_audit import check, read_trace
from .lap_window import LapWindow


def score(positions, preview, trace):
    lap = Lap()
    start = candidate = finish = None
    post = []
    previous = -1
    for stamp, point, status, stage in positions:
        check(stamp > previous, "timestamps out of order")
        previous = stamp
        if status == "post":
            check(finish is not None, "no completed route")
            if point:
                post.append((stamp, point))
            continue
        check(finish is None, "second run after finish")
        result = lap.observe(stamp, point)
        check(result == status and len(lap.history) == stage, "checkpoint mismatch")
        if lap.origin and start is None:
            # Northbound departure. An idle, tilted chassis can jitter by
            # six pixels. Only backdate motion after a sustained departure.
            advance = lap.origin[1]-point[1] if point else 0
            if advance < 3:
                candidate = None
            elif candidate is None or stamp-candidate > .60:
                candidate = stamp
            if advance >= 12:
                start = candidate
        if result == "finish":
            finish = stamp
    check(finish is not None and start is not None and len(post) >= 6,
          "no finish and stationary samples")
    end_xy = [median(p[k] for _, p in post[-6:]) for k in (0, 1)]
    crossing = lap.history[-1][2:]
    frames, commands, end = read_trace(preview, trace)
    window = LapWindow()
    ages, late = [], []
    for i, row in enumerate(commands):
        action, reason, index, capture, returned, left, right, deadline = row
        check((action, reason) == ("set_motors_returned", "fresh_command"), "interrupted")
        cause, pair, streak = frames[index]
        check(cause == "tracking" and streak >= 3 and pair == (left, right), "steering mismatch")
        # Return time is not admission time. Replay envelope and sequence on capture
        # times and check the actual deadlines separately, including late returns.
        check(window.accept(index, capture, left, right, capture), "sequence or envelope")
        check(capture <= returned <= deadline <= capture+.20002, "invalid lease")
        following = commands[i+1] if i+1 < len(commands) else end
        check(following[4] >= returned, "invalid return order")
        if following[4] > deadline:
            late.append((index, following[2], round((following[4]-deadline)*1000, 2)))
        ages.append((returned-capture)*1000)
    colors = Counter(s.split()[2] for s in preview.splitlines() if s.startswith("CONTEXT "))
    return dict(start_xy=lap.origin, first_motion_s=start, finish_s=finish, crossing_xy=crossing,
                lap_seconds=round(finish-start, 3), final_xy=end_xy,
                crossing_to_rest_px=round(hypot(end_xy[0]-crossing[0], end_xy[1]-crossing[1]), 2),
                gates=[(name, round(t-start, 3), x, y) for name, t, x, y in lap.history],
                updates=len(commands), first_frame=commands[0][2], last_frame=commands[-1][2],
                capture_to_return_ms=[round(median(ages), 2), round(max(ages), 2)],
                duration_to_stop_return_s=round(end[4]-commands[0][4], 5),
                next_return_after_previous_deadline_ms=late, zero_returned=True,
                colors=colors, physical_braking_mm=None)


def load(folder, tag):
    def read(extension):
        return (folder/(tag+extension)).read_text(encoding="utf8")
    positions = [json.loads(line) for line in read(".jsonl").splitlines()]
    return score(positions, read("-view.log"), read("-motor.log"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("tag")
    a = p.parse_args()
    print(json.dumps(load(a.folder, a.tag)))
