"""One entry point for AI-assisted simulation collection and dataset audit."""
import argparse
import json
import subprocess
import sys

from jetank_ml.common import contract, write_json
from jetank_ml.workflow import collection_plan, collect, local_path, prepare_dataset, readiness, unique_run
from jetank_ml.notebook import resolve_contract, resolve_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", help="Override label contract; collection defaults to action-conditioned pixel/visible-cause v6, audit follows its dataset")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "collect"):
        p = commands.add_parser(name)
        p.add_argument("--plan", default="workflows/collect_pilot.json")
        p.add_argument("--count", type=int, help="Override image count; keep complete scene groups")
        p.add_argument("--seed", type=int, help="Override the collection seed")
        if name == "collect":
            p.add_argument("--output")
            p.add_argument("--blender")
    p = commands.add_parser("prepare")
    p.add_argument("dataset")
    p.add_argument("--output")
    p.add_argument("--seed", type=int, default=42)
    p = commands.add_parser("audit")
    p.add_argument("manifest", nargs="?", default="latest")
    p.add_argument("--report")
    args = parser.parse_args()
    try:
        manifest = resolve_manifest(args.manifest) if args.command == "audit" else None
        spec = (resolve_contract(manifest, args.contract) if manifest else
                contract(local_path(args.contract or "configs/contract_motion_v6.json")))
        if args.command == "plan":
            _, report = collection_plan(local_path(args.plan), spec, args.count, args.seed)
        elif args.command == "collect":
            report = collect(local_path(args.plan), local_path(args.output) if args.output else unique_run("collection"), spec, args.blender, args.count, args.seed)
        elif args.command == "prepare":
            report = prepare_dataset(local_path(args.dataset), local_path(args.output) if args.output else unique_run("prepared"), spec, args.seed)
        else:
            report = readiness(manifest, spec)
            if args.report:
                write_json(local_path(args.report), report)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    except (ValueError, RuntimeError, OSError, subprocess.SubprocessError) as exc:
        print(json.dumps({"error": str(exc), "command": args.command}, ensure_ascii=False), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
