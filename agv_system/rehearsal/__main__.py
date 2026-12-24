"""Run 8B isolated measurements from the road worktree."""

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    sync = modes.add_parser("sync")
    sync.add_argument("--permanent-ack-loss", action="store_true")
    sync.add_argument("--final-wait", type=float, default=5.0)
    recover = modes.add_parser("recover-copy")
    recover.add_argument("--source", type=Path, required=True)
    video = modes.add_parser("video")
    for mode in (sync, video, recover):
        mode.add_argument("--out", type=Path, required=True, help="fresh artifact directory")
    video.add_argument("--handoff", type=Path, required=True)
    video.add_argument("--session", action="append")
    video.add_argument("--limit", type=int, help="short smoke run only")
    args = parser.parse_args()
    if args.mode == "sync":
        from .sync import measure
        measure(args.out, permanent=args.permanent_ack_loss, final_wait=args.final_wait)
    elif args.mode == "recover-copy":
        from .sync import recover_copy
        recover_copy(args.source, args.out)
    else:
        from .video import measure
        measure(args.out, args.handoff, args.session or ["e70c5bbb", "f28c3539"], args.limit)


if __name__ == "__main__":
    main()
