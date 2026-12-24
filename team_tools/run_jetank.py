"""Boot-entry foundation: diagnostics by default, existing drive gate retained."""
import argparse
from datetime import datetime
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "mobilenetv2_tools"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--engine", type=Path)
    p.add_argument("--mode", choices=("probe", "camera", "drive"), default="probe")
    p.add_argument("--camera", choices=("jetbot", "gstreamer"), default="jetbot")
    p.add_argument("--seconds", type=float, default=30)
    p.add_argument("--calibration", type=Path)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    output = args.output or ROOT / "team_tools/outbox" / datetime.now().strftime("device_%Y%m%d_%H%M%S_%f")
    if args.mode == "probe":
        from jetank_ml.nano import probe
        from jetank_ml.common import write_json
        result = probe()
        write_json(output / "environment.json", result)
        print(result)
        return 0
    if args.engine is None:
        p.error("--engine is required")
    if args.mode == "camera":
        from jetank_ml.device_check import camera_check
        print(camera_check(args.engine, output, args.seconds, source=args.camera))
    else:
        if args.calibration is None:
            p.error("--calibration is required; v6 real motor operation is not yet enabled")
        from jetank_ml.live import live_camera
        # No override/skip flag. v6 is rejected before Camera or MotorOwner.
        print(live_camera(args.engine, args.calibration, output, args.seconds, drive=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
