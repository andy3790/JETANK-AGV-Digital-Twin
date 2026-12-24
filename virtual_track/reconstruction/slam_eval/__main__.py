"""Prepare a recorded trial or score its per-frame results offline."""
import argparse
from pathlib import Path

from ._prepare import TRIALS, prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    create = actions.add_parser("prepare")
    create.add_argument("--root", type=Path, required=True)
    create.add_argument("--trial", choices=TRIALS, required=True)
    create.add_argument("--out", type=Path, required=True)
    evaluate = actions.add_parser("score")
    evaluate.add_argument("--bundle", type=Path, required=True)
    evaluate.add_argument("--results", type=Path)
    evaluate.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.root, args.trial, args.out)
    else:
        from ._score import score
        score(args.bundle, args.out, args.results)


if __name__ == "__main__":
    main()
