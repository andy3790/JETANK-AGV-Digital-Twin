"""Offline coverage and latency on complete 12_rejoin_priority archives."""

import argparse
from collections import Counter
import hashlib
import importlib.util
from itertools import groupby
import json
from pathlib import Path
import platform
from time import perf_counter_ns

import cv2
import numpy as np

from . import estimate_pair
from ._projection import _CONFIG


_LONG_GAP_S = 0.5


def _sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _read_session(handoff):
    spec = importlib.util.spec_from_file_location("read_session", handoff / "read_session.py")
    reader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reader)
    return reader


def _frames(reader, entry):
    """Fail explicitly if this complete-session benchmark would skip any pair."""
    events = (r for r in reader.events(entry) if r["kind"] == "frame")
    with reader.frame_archive(entry) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        if manifest["run_id"] != entry["run_id"] or manifest["dropped_frames"]:
            raise ValueError("Unexpected run ID or dropped archive frames")
        members = archive.namelist()
        if len(set(members)) != len(members):
            raise ValueError("Duplicate archive member")
        previous = None
        for frame, event in zip(manifest["frames"], events, strict=True):
            number, stamp = frame["frame"], frame["capture_mono_s"]
            if (number != event["frame"] or frame["camera_pts_ns"] != event["camera_pts_ns"]
                    or abs(stamp - event["capture_mono_s"]) > 1e-6):
                raise ValueError(f"Manifest/log mismatch at frame {number}")
            if previous and (number != previous[0] + 1 or stamp <= previous[1]):
                raise ValueError(f"Discontinuous capture at frame {number}")
            previous = number, stamp
            raw = np.frombuffer(archive.read(frame["image"]), dtype=np.uint8)
            yield number, stamp, cv2.imdecode(raw, cv2.IMREAD_COLOR)


def _gaps(rows):
    """Maximal consecutive rejected intervals, including both ends of a run."""
    for valid, group in groupby(rows, key=lambda row: row["valid"]):
        if not valid:
            block = list(group)
            first, last = block[0], block[-1]
            yield dict(from_frame=first["from_frame"], to_frame=last["to_frame"],
                       pairs=len(block), duration_s=last["to_s"] - first["from_s"])


def _summarize(rows):
    gaps = list(_gaps(rows))
    times = np.array([r["elapsed_ms"] for r in rows])
    intervals = np.array([r["to_s"] - r["from_s"] for r in rows])
    accepted = sum(r["valid"] for r in rows)
    return dict(
        frames=len(rows) + 1, pairs=len(rows), accepted=accepted,
        acceptance=accepted / len(rows), reasons=dict(Counter(r["reason"] for r in rows)),
        interval_s=dict(min=float(intervals.min()), median=float(np.median(intervals)),
                        max=float(intervals.max())),
        gap_count=len(gaps), rejected_s=sum(g["duration_s"] for g in gaps),
        longest_gap=max(gaps, key=lambda g: g["duration_s"], default=None),
        longest_gap_pairs=max((g["pairs"] for g in gaps), default=0),
        long_gap_threshold_s=_LONG_GAP_S,
        long_gaps=[g for g in gaps if g["duration_s"] >= _LONG_GAP_S],
        estimate_ms=dict(total=float(times.sum()), mean=float(times.mean()),
                         p50=float(np.median(times)), p95=float(np.percentile(times, 95))),
        position_error_W=None,
    )


def _evaluate(reader, key, output):
    entry = reader.session(key)
    frames = _frames(reader, entry)
    prev_id, prev_time, prev = next(frames)
    rows = []
    for curr_id, curr_time, curr in frames:
        dt = curr_time - prev_time
        start = perf_counter_ns()
        result = estimate_pair(prev, curr, dt)
        elapsed = (perf_counter_ns() - start) / 1e6
        rows.append(dict(from_frame=prev_id, to_frame=curr_id, from_s=prev_time,
                         to_s=curr_time, elapsed_ms=elapsed, **result))
        prev_id, prev_time, prev = curr_id, curr_time, curr

    summary = _summarize(rows)
    pairs = output / f"{key}.jsonl"
    with pairs.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    summary["run_id"] = entry["run_id"]
    summary["sha256"] = {entry[k]: _sha256(reader.ROOT / entry[k])
                         for k in ("log", "frame_archive")}
    summary["sha256"][pairs.name] = _sha256(pairs)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--handoff", type=Path, required=True, help="Folder with read_session.py")
    parser.add_argument("--output", type=Path, required=True, help="New report directory")
    args = parser.parse_args()
    reader = _read_session(args.handoff)
    cv2.setNumThreads(1)
    cv2.setRNGSeed(2026)
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(
        mode="offline_replay_without_position_ground_truth",
        python=platform.python_version(), numpy=np.__version__, opencv=cv2.__version__,
        opencv_threads=cv2.getNumThreads(), platform=platform.platform(),
        config_sha256=_sha256(_CONFIG),
        sessions={key: _evaluate(reader, key, args.output) for key in ("e70c5bbb", "e2bc4744")},
    )
    text = json.dumps(report, indent=2, allow_nan=False)
    (args.output / "summary.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
