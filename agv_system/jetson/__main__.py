"""Run R12 reference checks, recorded-drive scoring or a finite camera/loopback trial."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

from agv_system.edge import RejoinModel
from agv_system.edge.demo import Scenario, violations
from agv_system.edge.motor import local_stop
from .runtime import NanoModel, camera_trial, camera_ok


def replay(folder, model, name="clip.zip"):
    # Preserve the recording's time deltas. Inference never sees the expected PWM.
    control = [0.]
    matches = applied = differences = 0
    with ZipFile(folder / name) as clips:
        rows = json.loads(clips.read("timing.json"))
        origin = int(rows[0]["capture_mono_s"] * 1000) - 100
        sim = Scenario(lambda: model.new_policy(seconds=lambda: control[0]), origin=origin)
        with sim.service:
            sim.auto(.4)
            last_echo = 52
            for row in rows:
                frame = row["frame"]
                png = clips.read("frames/%08d.png" % frame)
                image = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
                captured = row["capture_mono_s"]
                control[0] = row["control_mono_s"]
                now = int(control[0] * 1000) - origin
                events = ()
                if now - last_echo >= 100:
                    last_echo = now
                    events = (sim.echo(),)
                sent = int(row["command_sent_mono_s"] * 1000) - origin
                c = sim.frame(now, frame, image, capture=int(captured * 1000) - origin,
                              pts=row["camera_pts_ns"], sent=sent, capture_s=captured, events=events)
                expected = tuple(row["command_pwm"])
                if c.steering and (c.steering.pwm or (0., 0.)) == expected:
                    matches += 1
                if any(sim.motor.pwm):
                    applied += 1
                if sim.motor.pwm != expected:
                    differences += 1
            sim.step(sent + 1, local_stop("CLIP_END"))
            end = sim.step(sent + 2)
            stopped = not any(sim.motor.pwm) and end.result.status.motor_output == "ZERO_CONFIRMED"
    cycles = list(sim.history())
    return dict(frames=len(rows), steering_matches=matches, mock_nonzero=applied,
                mock_differences=differences, stop_confirmed=stopped, final_pwm=sim.motor.pwm,
                inhibits=[r.reason for c in cycles for r in c.result.records if r.type == "INHIBIT"],
                violations=violations(cycles))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "replay", "camera"))
    parser.add_argument("--cpu", action="store_true", help="PC replay using ONNX Runtime")
    parser.add_argument("--seconds", type=int, default=5, choices=range(2, 31))
    args = parser.parse_args()
    if args.cpu and args.mode == "camera":
        parser.error("camera requires Jetson")
    cv2.setNumThreads(1)
    folder = Path.cwd()
    model = RejoinModel(folder) if args.cpu else NanoModel(folder)
    print(json.dumps(dict(examples=3, backend="cpu" if args.cpu else "TensorRT",
                          motor="MotorDouble")), flush=True)
    if args.mode == "check":
        return
    if args.mode == "replay":
        report = replay(folder, model)
        expired = replay(folder, model, "expired.zip")
        report["recorded_gap"] = expired
        ok = (report["frames"] == report["steering_matches"] == 36 and report["mock_nonzero"] > 0
              and not report["mock_differences"] and report["stop_confirmed"]
              and not any(report["final_pwm"]) and not report["violations"]
              and expired["inhibits"] == ["OBSERVATION_EXPIRED"] and expired["mock_nonzero"] == 1
              and expired["stop_confirmed"] and not any(expired["final_pwm"]) and not expired["violations"])
    else:
        from .vision import Camera
        report = camera_trial(model, Camera(), args.seconds)
        ok = camera_ok(report)
    print(json.dumps(dict(report, ok=ok, trial=args.mode), sort_keys=True), flush=True)
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
