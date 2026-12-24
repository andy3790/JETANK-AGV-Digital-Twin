"""Offline visual comparison. No movement, location fix or transition to arrival."""

import argparse
from dataclasses import asdict
from hashlib import file_digest, sha256
import json
from pathlib import Path

from agv_system.areas import AreaObserver
from agv_system.edge import Frame, RejoinModel
from agv_system.edge.replay import SESSIONS, images

from .junction import JunctionSelector


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def replay(handoff):
    version = Path(handoff) / "versions" / "12_rejoin_priority"
    session = "a0a1856c"
    folder = version / "sessions" / session
    runtime = version / "runtime"
    sources = [next(folder.glob("*.jsonl.gz")), next(folder.glob("*.clips.zip")),
               runtime / "drive.json", runtime / "road.onnx"]
    selectors = {cmd: JunctionSelector(cmd) for cmd in ("LEFT", "STRAIGHT", "RIGHT", None)}
    model = RejoinModel(runtime)
    policy = model.new_policy(seconds=lambda: control)
    observer = AreaObserver()
    candidates, trace = [], []
    frames = 0
    for row, bgr in images(folder):
        frames += 1
        capture, control = row["capture_mono_s"], row["control_mono_s"]
        now = int(control * 1000)
        frame = Frame(session, row["frame"], int(capture * 1000), bgr, capture_mono_s=capture)
        o = observer.observe(frame)
        if o.stops:
            candidates.append(dict(frame_id=frame.frame_id, stops=[asdict(p) for p in o.stops]))
        # One baseline inference per image. Neither recorded path nor operator
        # action, position, score or requested branch enters the base policy.
        lane = policy(frame, .4, lambda: now)
        if 268 <= frame.frame_id <= 272:
            results = {cmd or "NONE": asdict(selector.step(frame, now, lane))
                       for cmd, selector in selectors.items()}
            trace.append(dict(frame_id=frame.frame_id, capture_ms=frame.capture_ms,
                              control_ms=now, bgr_sha256=sha256(frame.bgr.tobytes()).hexdigest(),
                              base=asdict(lane), previews=results))

    if frames != SESSIONS[session] or [t["frame_id"] for t in trace] != list(range(268, 273)):
        raise ValueError("incomplete recording")
    for command in ("LEFT", "STRAIGHT"):
        steps = [t["previews"][command] for t in trace]
        if [s["phase"] for s in steps] != ["ENTRY", "CONFIRMED", "SELECTED", "SELECTED", "ABORTED"]:
            raise AssertionError((command, steps))
        for step in steps[2:4]:
            if step["selected"]["direction"] != command or not any(step["preview_pwm"]):
                raise AssertionError(step)
    for t in trace:
        for name, reason in [("NONE", "NO_COMMAND"), ("RIGHT", "UNSUPPORTED_DIRECTION")]:
            result = t["previews"][name]
            if result["reason"] != reason or result["selected"] or any(result["preview_pwm"]):
                raise AssertionError(result)
        if t["frame_id"] in (270, 271):
            a, b = (t["previews"][k] for k in ("LEFT", "STRAIGHT"))
            if a["candidates"] != b["candidates"] or a["preview_pwm"] == b["preview_pwm"]:
                raise AssertionError("expected different choices from identical observations")
    return dict(source="physical_recording_replay", session=session, frames=frames,
                sha256={p.name: digest(p) for p in sources}, policy_max_pwm=.4,
                stop_observations=candidates, trace=trace, motor_writes=0,
                physical_arrival="UNKNOWN", mission_started=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("handoff", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = replay(args.handoff)
    with args.output.open("x", encoding="utf-8", newline="\n") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")
    print(report["session"], report["frames"], "frames,", len(report["stop_observations"]),
          "frames with stop observations, no mission")
    for row in report["trace"]:
        print(row["frame_id"], {k: (v["phase"], v["preview_pwm"])
                                for k, v in row["previews"].items()})
    print(digest(args.output), args.output)


if __name__ == "__main__":
    main()
