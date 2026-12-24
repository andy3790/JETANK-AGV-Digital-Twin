"""Reproduce the two 1C replay comparisons. No ground truth or device access."""

import argparse
from collections import Counter
from hashlib import sha256
from itertools import groupby, tee
import json
import math
from pathlib import Path
import sys

import cv2
import numpy as np

from .._profile import CAMERA_CONFIG, DRIVE_CONFIG
from ..replay import Session
from . import estimate_poses


_METHODS = ("pwm", "flow", "fused", "landmark")


def _digest(path):
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _spans(rows):
    spans = []
    for valid, group in groupby(rows, lambda r: r["valid"]):
        chunk = list(group)
        start, end = chunk[0], chunk[-1]
        spans.append(dict(valid=valid, frames=len(chunk), first=start["frame_id"],
                          last=end["frame_id"], start_s=start["capture_mono_s"],
                          end_s=end["capture_mono_s"]))
    return spans


def _summarize(rows):
    spans = _spans(rows)
    confidence = [r["confidence"] for r in rows if r["valid"]]
    markers = [dict(frame=r["frame_id"], **r["landmark"]) for r in rows if "landmark" in r]
    return dict(
        valid_frames=len(confidence), total_frames=len(rows),
        valid_pair_seconds=sum(s["end_s"] - s["start_s"] for s in spans if s["valid"]),
        max_blind_s=max(r.get("blind_s", 0) for r in rows),
        sources=Counter(r["source"] for r in rows),
        reasons=Counter(r["reason"] for r in rows),
        median_confidence=float(np.median(confidence)) if confidence else None,
        landmark_decisions=Counter(m["decision"] for m in markers),
        landmark_evidence=[m for m in markers if "comparisons" in m],
        position_error_W=None, heading_error_rad=None, spans=spans,
    )


def _compare(session, output, expected):
    # tee is advanced in lockstep. Retain small result dicts, never a video.
    original, *copies = tee(session.iter_frames(), len(_METHODS) + 1)
    streams = [estimate_poses(frames, session.iter_motors(), method)
               for frames, method in zip(copies, _METHODS)]
    rows = {name: [] for name in _METHODS}
    for index, (frame, *poses) in enumerate(zip(original, *streams, strict=True), 1):
        if frame["frame_id"] != index or not frame["valid"]:
            raise ValueError(f"unexpected input at {session.key}/{index}")
        for method, pose in zip(_METHODS, poses):
            if any(frame[k] != pose[k] for k in ("session_key", "frame_id", "capture_mono_s")):
                raise ValueError(f"misaligned {method} at {index}")
            coords = [pose[k] for k in ("x_W", "y_W", "yaw_rad")]
            if pose["valid"]:
                if not all(map(math.isfinite, coords)) or not 0 < pose["confidence"] <= 1:
                    raise ValueError(f"bad pose for {method} at {index}")
            elif any(c is not None for c in coords) or pose["confidence"] != 0:
                raise ValueError(f"published unknown pose for {method} at {index}")
            rows[method].append(pose)
    if len(rows["pwm"]) != expected:
        raise ValueError(f"unexpected frame count for {session.key}")

    result = dict(input_sha256={k: _digest(session.root / session.entry[k])
                               for k in ("log", "frame_archive")}, methods={})
    for method, poses in rows.items():
        path = output / f"{session.key}-{method}.jsonl"
        with path.open("x", encoding="utf-8", newline="\n") as stream:
            for row in poses:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
        summary = _summarize(poses)
        summary.update(file=path.name, sha256=_digest(path))
        result["methods"][method] = summary
        print(session.key, method, summary["valid_frames"], "/", expected,
              summary["sources"], "max blind seconds", round(summary["max_blind_s"], 3))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--handoff", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="new output directory")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    report = dict(kind="offline_replay", python=sys.version.split()[0],
                  numpy=np.__version__, opencv=cv2.__version__,
                  profile_sha256=_digest(DRIVE_CONFIG),
                  config_sha256=_digest(CAMERA_CONFIG), sessions={})
    for key, expected in (("e70c5bbb", 1164), ("f28c3539", 1037)):
        report["sessions"][key] = _compare(Session(key, root=args.handoff), args.output, expected)
    path = args.output / "summary.json"
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(path, _digest(path))


if __name__ == "__main__":
    main()
