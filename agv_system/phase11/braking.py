"""Summarize independent measurements after a test. No actuation or calibration."""
import argparse
import csv
import json
from math import isfinite
from pathlib import Path
from statistics import median


HEADER = ("trial_id", "source", "surface", "stop_source", "request_ms", "zero_write_ms",
          "zero_ack_ms", "body_stop_ms", "speed_mps", "travel_mm", "evidence")


def number(value):
    if value == "":
        return None
    x = float(value)
    if not isfinite(x) or x < 0:
        raise ValueError("expected a finite nonnegative measurement")
    return x


def trial(row):
    if None in row or None in row.values():
        raise ValueError("wrong column count")
    row = {k: v.strip() for k, v in row.items()}
    if not all(row[key] for key in HEADER[:4]) or row["source"] not in ("field", "synthetic"):
        raise ValueError("trial, source, surface and stop source required")
    request, write, ack, stopped, speed, travel = [number(row[k]) for k in HEADER[4:10]]
    if request is None or any(t is not None and t < request for t in (write, ack, stopped)):
        raise ValueError("use a common timeline starting with a stop request")
    if ack is not None and (write is None or ack < write):
        raise ValueError("zero reply must follow its write")
    if any(x is not None for x in (stopped, speed, travel)) and not row["evidence"]:
        raise ValueError("independent observation reference required")
    if travel is not None and stopped is None:
        raise ValueError("distance to stop requires an observed stop")
    # A delayed API reply can legitimately arrive after the body stops.
    return dict(trial_id=row["trial_id"], source=row["source"], surface=row["surface"],
                stop_source=row["stop_source"], evidence=row["evidence"] or None,
                request_to_write_ms=None if write is None else write - request,
                request_to_ack_ms=None if ack is None else ack - request,
                request_to_body_ms=None if stopped is None else stopped - request,
                speed_mps=speed, travel_mm=travel)


def summarize(stream):
    reader = csv.DictReader(stream)
    if tuple(reader.fieldnames or ()) != HEADER:
        raise ValueError("use the braking.csv header")
    rows, ids = [], set()
    for record in reader:
        try:
            r = trial(record)
            if r["trial_id"] in ids or (rows and r["source"] != rows[0]["source"]):
                raise ValueError("duplicate trial or mixed evidence sources")
        except ValueError as exc:
            raise ValueError("line {}: {}".format(reader.line_num, exc)) from exc
        ids.add(r["trial_id"])
        rows.append(r)

    # Keep surface, trigger and measured starting speed separate.
    groups = {}
    for r in rows:
        key = r["surface"], r["stop_source"], r["speed_mps"]
        groups.setdefault(key, []).append(r)
    results = []
    for (surface, stop, speed), samples in groups.items():
        summary = dict(surface=surface, stop_source=stop, speed_mps=speed, n=len(samples))
        for k in ("request_to_write_ms", "request_to_ack_ms", "request_to_body_ms", "travel_mm"):
            xs = [r[k] for r in samples if r[k] is not None]
            summary[k] = dict(n=len(xs), median=median(xs), maximum=max(xs)) if xs else None
        results.append(summary)
    return dict(source=rows[0]["source"] if rows else None, trials=rows, groups=results,
                observed_stops=sum(r["request_to_body_ms"] is not None for r in rows),
                motion_authorized=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    args = parser.parse_args()
    with args.csv.open(encoding="utf-8-sig", newline="") as f:
        print(json.dumps(summarize(f), indent=2, ensure_ascii=False, allow_nan=False))
