"""Offline cross-check of an R12 camera trace and the motor worker return values."""
import argparse
from ast import literal_eval
import json
from math import isfinite
from pathlib import Path
import re
from statistics import median

from .trial_window import TrialWindow


def check(condition, label):
    if not condition:
        raise ValueError(label)


def read_trace(preview, trace):
    frames = {}
    for line in preview.splitlines():
        if not line.startswith("PREVIEW "):
            continue
        match = re.fullmatch(r"PREVIEW (\d+) (\S+) (None|\([^)]+\)) (\S+) (\d+)", line)
        check(match, "invalid preview")
        frame, cause, pair, _, streak = match.groups()
        check(int(frame) not in frames, "repeated camera frame")
        frames[int(frame)] = cause, literal_eval(pair), int(streak)

    traces = [line[6:] for line in trace.splitlines() if line.startswith("TRACE ")]
    check(len(traces) == 1, "missing or repeated motor trace")
    rows = literal_eval(traces[0])
    check(len(rows) >= 3 and all(len(r) == 8 for r in rows), "incomplete worker trace")
    first, *commands, end = rows
    for r, reason in ((first, "startup"), (end, "worker_exit")):
        check(r[:2] == ("stop_returned", reason) and r[5:7] == (0., 0.) and isfinite(r[4]),
              "missing zero return at " + reason)
    check(first[4] <= commands[0][4] and end[2:4] == commands[-1][2:4], "unmatched boundary")
    return frames, commands, end


def audit(preview, trace):
    frames, commands, end = read_trace(preview, trace)
    window = TrialWindow()
    ages, margins = [], []
    for row, following in zip(commands, commands[1:] + [end], strict=True):
        action, reason, index, capture, returned, left, right, expires = row
        check((action, reason) == ("set_motors_returned", "fresh_command"), "motion interrupted")
        check(index in frames, "missing camera prediction")
        cause, pair, streak = frames[index]
        check(cause == "tracking" and streak >= 3 and pair == (left, right), "prediction mismatch")
        # Returns are later than command admission. Also check the actual prior lease below.
        check(window.accept(index, capture, left, right, returned), "invalid motor update")
        check(isfinite(expires) and returned <= following[4] <= expires
              and expires <= min(capture + .20, returned + .18) + .00002, "output deadline")
        ages.append((returned-capture)*1000)
        margins.append((expires-following[4])*1000)
    return dict(first_frame=commands[0][2], last_frame=commands[-1][2], updates=len(commands),
                elapsed_to_stop_return_ms=round(1000*(end[4]-commands[0][4]), 2),
                capture_to_return_median_ms=round(median(ages), 2),
                capture_to_return_max_ms=round(max(ages), 2),
                min_margin_to_next_return_ms=round(min(margins), 2),
                preview_only_after_last=sum(i > end[2] for i in frames),
                zero_returned=True, physical_braking_ms=None, physical_braking_mm=None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("preview", type=Path)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.preview.read_text(encoding="utf8"),
                           args.trace.read_text(encoding="utf8")), indent=2))
