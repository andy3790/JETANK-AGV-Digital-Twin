"""Offline viewer entry point for synthetic and read-only recording playback."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2

from ._sources import demo_controller, recording_controller
from ._web import serve


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true", help="synthetic camera and mock trajectory")
    source.add_argument("--session", help="1A recording session key")
    provider = parser.add_mutually_exclusive_group()
    provider.add_argument("--mock-pose", action="store_true", help="use a labeled mock trajectory")
    provider.add_argument("--poses", type=Path, help="1C pose JSONL keyed by session and frame ID")
    parser.add_argument("--root", type=Path, help="read-only 1A handoff directory")
    parser.add_argument("--span", type=float, default=2.4, help="fixed map width in W")
    parser.add_argument("--headless", action="store_true", help="render up to the selected index")
    parser.add_argument("--index", type=int, help="zero-based headless index (-1 for empty)")
    parser.add_argument("--output", type=Path, help="write a new PNG in headless mode")
    parser.add_argument("--port", type=int, default=0, help="loopback browser port, 0 for automatic")
    args = parser.parse_args(argv)
    if args.session and not (args.mock_pose or args.poses):
        parser.error("--session requires --mock-pose or --poses")
    if args.demo and (args.mock_pose or args.poses or args.root):
        parser.error("--demo supplies its own camera and mock poses")
    if not args.headless and (args.index is not None or args.output is not None):
        parser.error("--index and --output require --headless")

    controller = None
    try:
        controller = (demo_controller(args.span) if args.demo else
                      recording_controller(args.session, args.root, args.poses, args.span))
        if not args.headless:
            serve(controller, args.port, mock=args.demo or args.mock_pose)
            return

        index = args.index if args.index is not None else controller.frame_count - 1
        image = controller.seek(index)
        report = dict(index=index, frame_count=controller.frame_count,
                      data_label=controller.viewer.data_label, mock_provider=args.demo or args.mock_pose,
                      shape=list(image.shape), bgr_sha256=hashlib.sha256(image.tobytes()).hexdigest(),
                      **controller.viewer.status)
        if args.output is not None:
            ok, png = cv2.imencode(".png", image)
            if not ok:
                raise ValueError("PNG encoding failed")
            with args.output.open("xb") as stream:
                stream.write(png.tobytes())
            report.update(png=str(args.output), png_sha256=hashlib.sha256(png).hexdigest())
        print(json.dumps(report, ensure_ascii=True))
    except (OSError, ValueError, KeyError, OverflowError) as exc:
        parser.exit(1, f"{exc}\n")
    finally:
        if controller is not None:
            controller.close()


if __name__ == "__main__":
    main()
