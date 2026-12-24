#!/usr/bin/env python3
"""CLI for the team plan. Use --help or <command> --help."""
import argparse
import json
from pathlib import Path

from jetank_ml.common import ROOT, output_names, contract, read_json, read_jsonl, write_json, write_jsonl


def positive(value):
    value = int(value)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--contract", help="Override contract; otherwise follow manifest/checkpoint, or action-conditioned pixel/visible-cause v6 for new data")
    p.add_argument("--threads", type=positive, default=4, help="PC Torch CPU threads")
    sub = p.add_subparsers(dest="command")
    q = sub.add_parser("convert-sim", help="Adapt virtual_track images/masks/depth into observable labels")
    q.add_argument("dataset"); q.add_argument("output")
    q = sub.add_parser("import-real", help="Index real images with missing labels; preserve legacy hints only")
    q.add_argument("folder"); q.add_argument("output"); q.add_argument("--session", required=True); q.add_argument("--camera-version", required=True)
    q = sub.add_parser("validate", help="Check contracts, labels, images and split leakage")
    q.add_argument("manifest"); q.add_argument("--report")
    q = sub.add_parser("split", help="Merge manifests and split entire session/obstacle-instance groups")
    q.add_argument("manifests", nargs="+"); q.add_argument("--output", required=True); q.add_argument("--seed", type=int, default=42); q.add_argument("--heldout-types", nargs="*", default=[])
    q = sub.add_parser("annotate", help="Generate a self-contained local HTML annotation page")
    q.add_argument("manifest"); q.add_argument("output")
    q = sub.add_parser("apply-annotations", help="Import annotations; metric coordinates need measured camera calibration")
    q.add_argument("manifest"); q.add_argument("annotations"); q.add_argument("output"); q.add_argument("--camera")
    q = sub.add_parser("calibrate-ground", help="Fit camera-to-body extrinsics from measured K/D and ground points, validate held-out points")
    q.add_argument("camera"); q.add_argument("points"); q.add_argument("output"); q.add_argument("--max-pixel-error", type=float, default=2.0); q.add_argument("--max-ground-error", type=float, default=0.01)
    q = sub.add_parser("init-backbone", help="Download official V2 weights once, fingerprint the shared backbone")
    q.add_argument("output"); q.add_argument("--random-init", action="store_true", help="TEST ONLY; never valid for driving"); q.add_argument("--seed", type=int, default=42)
    q = sub.add_parser("train", help="Independent collision/road or joint late-backbone tuning")
    q.add_argument("task", choices=["collision", "road", "joint"]); q.add_argument("checkpoint"); q.add_argument("manifest"); q.add_argument("output_dir")
    q.add_argument("--epochs", type=positive, default=10); q.add_argument("--batch-size", type=positive, default=16); q.add_argument("--device", default="cpu"); q.add_argument("--seed", type=int, default=42); q.add_argument("--unfreeze-from", type=int, default=14); q.add_argument("--max-batches", type=positive, help="SMOKE TEST ONLY")
    q = sub.add_parser("merge", help="Refuse mismatched backbones and verify independent/shared output parity")
    q.add_argument("backbone"); q.add_argument("collision"); q.add_argument("road"); q.add_argument("output"); q.add_argument("--manifest")
    q = sub.add_parser("evaluate", help="Task metrics, source/scenario slices and optional prediction dump")
    q.add_argument("checkpoint"); q.add_argument("manifest"); q.add_argument("--split", choices=["train", "val", "test"], default="val"); q.add_argument("--device", default="cpu"); q.add_argument("--report", required=True); q.add_argument("--predictions")
    q = sub.add_parser("compare-metrics", help="Check joint model regression against merged baseline on the same split")
    q.add_argument("baseline"); q.add_argument("candidate"); q.add_argument("--report", required=True)
    q = sub.add_parser("export-onnx", help="Fixed batch1 opset12, checker + ONNX Runtime parity")
    q.add_argument("checkpoint"); q.add_argument("output"); q.add_argument("--allow-untrained", action="store_true")
    q = sub.add_parser("reference-pack", help="Freeze same validation tensors and PC outputs for Nano parity")
    q.add_argument("checkpoint"); q.add_argument("manifest"); q.add_argument("output"); q.add_argument("--split", choices=["val", "test"], default="val")
    q = sub.add_parser("run-onnx", help="Run the exact reference tensors through ONNX Runtime on PC")
    q.add_argument("onnx"); q.add_argument("reference"); q.add_argument("output")
    q = sub.add_parser("compare-packs", help="Compare Nano FP16 outputs with PC outputs and optionally task metrics")
    q.add_argument("reference"); q.add_argument("candidate"); q.add_argument("--manifest"); q.add_argument("--logit-atol", type=float, default=0.05); q.add_argument("--coordinate-atol", type=float, default=0.005); q.add_argument("--report", required=True)
    q = sub.add_parser("replay-control", help="Dry-run controller on prediction JSONL; no motors")
    q.add_argument("predictions"); q.add_argument("calibration"); q.add_argument("output"); q.add_argument("--frame-age", type=float, default=0.1)
    q = sub.add_parser("probe", help="Read JetPack/TensorRT/Python/device environment; no motor access")
    q.add_argument("--report")
    q = sub.add_parser("build-engine", help="Build FP16 TensorRT engine ON THE NANO")
    q.add_argument("onnx"); q.add_argument("output"); q.add_argument("--workspace-mb", type=positive, default=256)
    q = sub.add_parser("run-engine", help="Nano parity pack + synchronized inference latency")
    q.add_argument("engine"); q.add_argument("reference"); q.add_argument("output"); q.add_argument("--warmup", type=positive, default=20); q.add_argument("--repeats", type=positive, default=5)
    q = sub.add_parser("camera-benchmark", help="Nano camera-to-decision benchmark, dry-run by default")
    q.add_argument("engine"); q.add_argument("calibration"); q.add_argument("output_dir"); q.add_argument("--seconds", type=positive, default=60); q.add_argument("--fps", type=positive, default=21); q.add_argument("--drive", action="store_true", help="ACTUAL MOTORS; requires measured model-matched calibration"); q.add_argument("--warmup", type=positive, default=20)
    return p


def run(a):
    cmd = a.command
    if a.contract:
        spec = contract(a.contract)
    elif getattr(a, "manifest", None):
        from jetank_ml.data import dataset_contract
        spec = dataset_contract(a.manifest)
    elif getattr(a, "manifests", None):
        from jetank_ml.data import dataset_contract
        spec = dataset_contract(a.manifests[0])
    elif getattr(a, "checkpoint", None) or (cmd == "merge" and a.backbone):
        from jetank_ml.model import load_checkpoint
        _, record = load_checkpoint(getattr(a, "checkpoint", None) or a.backbone)
        spec = record["contract"]
    elif cmd == "compare-packs":
        from jetank_ml.common import digest
        ref = read_json(Path(a.reference).with_suffix(".json"))
        matches = [contract(p) for p in (ROOT/"configs").glob("contract*.json")]
        spec = next((v for v in matches if digest(v) == ref["contract_hash"]), None)
        if spec is None:
            raise ValueError("Reference contract not found; pass --contract")
    else:
        spec = contract(ROOT / "configs/contract_motion_v6.json")
    if cmd in ("init-backbone", "train", "merge", "evaluate", "export-onnx", "reference-pack", "compare-packs", "compare-metrics"):
        import torch
        torch.set_num_threads(a.threads)
    if cmd == "convert-sim":
        from jetank_ml.data import convert_sim
        return convert_sim(a.dataset, a.output, spec)
    if cmd == "import-real":
        from jetank_ml.data import import_real
        return import_real(a.folder, a.output, spec, a.session, a.camera_version)
    if cmd == "validate":
        from jetank_ml.data import validate
        report = validate(a.manifest, spec)
        if a.report: write_json(a.report, report)
        return report
    if cmd == "split":
        from jetank_ml.data import split_manifests
        return split_manifests(a.manifests, a.output, spec, a.seed, a.heldout_types)
    if cmd == "annotate":
        from jetank_ml.annotation import annotation_page
        return annotation_page(a.manifest, a.output, spec)
    if cmd == "apply-annotations":
        from jetank_ml.data import apply_annotations
        return apply_annotations(a.manifest, a.annotations, a.output, spec, a.camera)
    if cmd == "calibrate-ground":
        from jetank_ml.calibration import calibrate_ground
        return calibrate_ground(a.camera, a.points, a.output, a.max_pixel_error, a.max_ground_error)
    if cmd == "init-backbone":
        from jetank_ml.model import init_backbone
        return init_backbone(a.output, spec, a.random_init, a.seed)
    if cmd == "train":
        from jetank_ml.learning import train
        return train(a.task, a.checkpoint, a.manifest, spec, a.output_dir, a.epochs, a.batch_size, a.device, a.seed, a.unfreeze_from, a.max_batches)
    if cmd == "merge":
        from jetank_ml.artifacts import merge_heads
        return merge_heads(a.backbone, a.collision, a.road, a.output, spec, a.manifest)
    if cmd == "evaluate":
        from jetank_ml.learning import evaluate
        return evaluate(a.checkpoint, a.manifest, spec, a.split, a.device, a.report, a.predictions)
    if cmd == "compare-metrics":
        from jetank_ml.learning import no_regression
        b, c = read_json(a.baseline), read_json(a.candidate)
        for key in ("contract_hash", "split", "dataset_version", "split_version"):
            if key not in b or b[key] != c.get(key): raise ValueError("Metric reports must use identical datasets/splits/contracts")
        report = {"passed": no_regression(b["metrics"], c["metrics"], "joint"), "baseline": b["metrics"], "candidate": c["metrics"]}
        write_json(a.report, report)
        return report
    if cmd == "export-onnx":
        from jetank_ml.artifacts import export_onnx
        return export_onnx(a.checkpoint, a.output, spec, a.allow_untrained)
    if cmd == "reference-pack":
        from jetank_ml.artifacts import reference_pack
        return reference_pack(a.checkpoint, a.manifest, a.output, spec, a.split)
    if cmd == "run-onnx":
        from jetank_ml.artifacts import run_onnx
        return run_onnx(a.onnx, a.reference, a.output)
    if cmd == "compare-packs":
        from jetank_ml.artifacts import compare_packs
        report = compare_packs(a.reference, a.candidate, spec, a.manifest, a.logit_atol, a.coordinate_atol)
        write_json(a.report, report)
        return report
    if cmd == "replay-control":
        import numpy as np
        from jetank_ml.controller import choose
        from jetank_ml.common import require_new
        require_new(a.output)
        calibration = read_json(a.calibration)
        rows = [{"id": r["id"], "command": choose(tuple(np.asarray(r["outputs"][key])[None] for key in output_names(spec)), spec, calibration, a.frame_age, motions=r.get("motions"))} for r in read_jsonl(a.predictions)]
        write_jsonl(a.output, rows)
        return {"frames": len(rows), "motor_access": False, "output": a.output}
    if cmd == "probe":
        from jetank_ml.nano import probe
        report = probe()
        if a.report: write_json(a.report, report)
        return report
    if cmd == "build-engine":
        from jetank_ml.nano import build_engine
        return build_engine(a.onnx, a.output, a.workspace_mb)
    if cmd == "run-engine":
        from jetank_ml.nano import run_pack
        return run_pack(a.engine, a.reference, a.output, a.warmup, a.repeats)
    if cmd == "camera-benchmark":
        from jetank_ml.live import live_camera
        return live_camera(a.engine, a.calibration, a.output_dir, a.seconds, a.fps, a.drive, a.warmup)
    raise ValueError("Select a command; see --help")


def main():
    p = parser()
    args = p.parse_args()
    if args.command is None:
        p.print_help()
        return 0
    try:
        result = run(args)
    except (ValueError, FileNotFoundError, ImportError) as exc:
        p.exit(2, "ERROR: " + str(exc) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 1 if isinstance(result, dict) and result.get("passed") is False else 0


if __name__ == "__main__":
    raise SystemExit(main())
