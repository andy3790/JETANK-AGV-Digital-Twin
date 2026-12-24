"""JSON Lines CLI for local, offline replay."""

import argparse
from hashlib import sha256
from itertools import islice
import json

from . import Session, audit


def _play(args):
    session = Session(args.key, root=args.root)
    streams = dict(frames=session.iter_frames, motors=session.iter_motors,
                   events=session.iter_events, timeline=session.iter_timeline)
    for row in islice(streams[args.stream](), args.limit):
        if not args.raw:
            row.pop("raw")
        bgr = row.pop("bgr", None)
        if bgr is not None:
            row["bgr_sha256"] = sha256(bgr).hexdigest()
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", help="handoff directory (default JETANK_HANDOFF or cwd)")
    commands = parser.add_subparsers(dest="command", required=True)
    play = commands.add_parser("play", help="replay records to stdout without timing delays")
    play.add_argument("key", help="session_key or full run_id")
    play.add_argument("--stream", choices=("frames", "motors", "events", "timeline"), default="frames")
    play.add_argument("--limit", type=int, help="maximum number of records")
    play.add_argument("--raw", action="store_true", help="include original JSONL fields")
    check = commands.add_parser("audit", help="check all records and decode all linked images")
    check.add_argument("keys", nargs="+")
    args = parser.parse_args()
    if getattr(args, "limit", None) is not None and args.limit < 0:
        parser.error("--limit must be nonnegative")
    try:
        if args.command == "play":
            output = _play(args)
        else:
            output = (audit(key, root=args.root) for key in args.keys)
        for item in output:
            print(json.dumps(item))
    except (OSError, ValueError, KeyError, ImportError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
