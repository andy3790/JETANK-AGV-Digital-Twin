"""Discovery counts from read-only v12 recordings and example observations."""

import argparse
from collections import Counter
from dataclasses import asdict
from hashlib import file_digest
import json
from pathlib import Path

from agv_system.edge import Frame
from agv_system.edge.replay import SESSIONS, images
from . import AreaObserver, PathEvidence


# Image review and motion comparison samples, used only after observation.
REVIEW_FRAMES = {"a0a1856c": {1, 56, 111, 166, 221, 276, 331},
                 "99dbb124": {428, 429, 430}}


def _sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _recorded_path(row, frame):
    observation = row.get("track_observation") or {}
    if observation.get("support") != "stripe" or observation.get("fork_bands"):
        # Preserve the recorded-path experiment as a separate pass. An empty
        # current trace explicitly disables the camera-only fallback in this pass.
        points = ()
    else:
        points = tuple(map(tuple, observation.get("path", ())))
    return PathEvidence(frame.boot_id, frame.frame_id, frame.capture_ms, points)


def replay(root, session_keys, recorded_path=False):
    reports, examples = [], []
    for session in session_keys:
        folder = root / "versions" / "12_rejoin_priority" / "sessions" / session
        observer = AreaObserver()
        colors, boundaries, area_motion = Counter(), Counter(), Counter()
        stop_colors, stop_evidence, stop_motion = Counter(), Counter(), Counter()
        count = area_frames = stop_frames = stable_frames = 0
        for count, (row, bgr) in enumerate(images(folder), 1):
            capture = row["capture_mono_s"]
            frame = Frame(session, row["frame"], int(capture * 1000), bgr,
                          capture_mono_s=capture)
            result = observer.observe(frame, _recorded_path(row, frame) if recorded_path else None)
            colors.update(a.color or "red_or_orange" for a in result.areas)
            boundaries.update(a.boundary for a in result.areas)
            area_motion.update(a.motion for a in result.areas)
            stop_colors.update(s.color for s in result.stops)
            stop_evidence.update([result.stop_evidence])
            stop_motion.update(s.motion for s in result.stops)
            area_frames += bool(result.areas)
            stable_frames += any(a.stable for a in result.areas)
            stop_frames += bool(result.stops)
            if (frame.frame_id in REVIEW_FRAMES.get(session, ())
                    or (result.stops and stop_frames == 1)):
                examples.append(asdict(result))
        if count != SESSIONS[session]:
            raise ValueError(f"unexpected frame count in {session}: {count}")
        reports.append({
            "session": session, "frames": count, "area_frames": area_frames,
            "stable_area_frames": stable_frames, "stop_frames": stop_frames,
            "color_components": dict(colors), "boundaries": dict(boundaries), "area_motion": dict(area_motion),
            "stop_candidates": dict(stop_colors), "stop_evidence": dict(stop_evidence),
            "stop_motion": dict(stop_motion),
            "source_sha256": {p.name: _sha(p) for p in sorted(folder.glob("*.gz")) +
                              sorted(folder.glob("*.clips.zip"))},
        })
    return {
        "source": "physical_recording_replay",
        "mode": "recorded_image_derived_path" if recorded_path else "bgr_only",
        "sessions": reports, "examples": examples,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("handoff_root", type=Path)
    parser.add_argument("--session", choices=SESSIONS, action="append")
    parser.add_argument("--recorded-path", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = replay(args.handoff_root, args.session or SESSIONS, args.recorded_path)
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(payload)
        print(report["mode"], [(s["session"], s["frames"], s["area_frames"], s["stop_frames"])
                               for s in report["sessions"]])
    else:
        print(payload, end="")


if __name__ == "__main__":
    main()
