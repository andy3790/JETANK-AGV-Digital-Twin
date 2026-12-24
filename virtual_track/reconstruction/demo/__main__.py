"""Replay version 12 recordings or independently evaluate the version 04 drive."""

import argparse
from pathlib import Path

import cv2

from . import LATEST, METHODS, audit_batch, replay


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("play", "batch", "evaluate"))
    parser.add_argument("--root", type=Path, required=True, help="read-only handoff root")
    parser.add_argument("--out", type=Path, required=True, help="new artifacts directory")
    parser.add_argument("--session", choices=LATEST, help="play only, default e70c5bbb")
    parser.add_argument("--method", choices=METHODS, help="replay only, default landmark")
    parser.add_argument("--headless", action="store_true", help="play without loopback viewer")
    args = parser.parse_args(argv)
    if args.action != "play" and (args.session or args.headless):
        parser.error("--session and --headless apply only to play")
    cv2.setNumThreads(1)
    if args.action == "evaluate":
        if args.method:
            parser.error("evaluation always compares all four methods")
        from .evaluation import evaluate
        evaluate(args.root, args.out)
    elif args.action == "batch":
        args.out.mkdir(parents=True, exist_ok=False)
        for key in LATEST:
            replay(key, args.root, args.out / key, args.method or "landmark")
        audit_batch(args.root, args.out)
    else:
        key = args.session or "e70c5bbb"
        replay(key, args.root, args.out, args.method or "landmark")
        if not args.headless:
            from ..viewer.__main__ import main as viewer_main
            viewer_main(["--session", key, "--root", str(args.root),
                         "--poses", str(args.out / "poses.jsonl")])


if __name__ == "__main__":
    main()
