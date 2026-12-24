"""Exercise the complete PC workflow with tiny, non-deployable training runs."""
import argparse
from pathlib import Path
import torch
import torchvision

from jetank_ml.common import contract, pixel_waypoints, require_new, write_json
from jetank_ml.data import validate
from jetank_ml.learning import train
from jetank_ml.artifacts import merge_heads, export_onnx, reference_pack, run_onnx, compare_packs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backbone", default="artifacts/shared_backbone.pt")
    p.add_argument("--manifest", default="data/photo_v2_outer_split.jsonl")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--contract")
    args = p.parse_args()
    torch.set_num_threads(4)
    spec = contract(args.contract)
    root = Path(args.output_dir)
    require_new(root)
    root.mkdir(parents=True)
    report = {"purpose": "PC integration verification only; not driving quality", "deployment_ready": False,
              "torch": str(torch.__version__), "torchvision": str(torchvision.__version__), "data": validate(args.manifest, spec)}
    for task in ("collision", "road"):
        result = train(task, args.backbone, args.manifest, spec, root / task, epochs=1, batch_size=8, max_batches=1)
        report[task] = {"completed": True, "last": result["last"]}
    merged = root / "merged.pt"
    report["merge"] = merge_heads(args.backbone, root / "collision/last.pt", root / "road/last.pt", merged, spec, args.manifest)
    result = train("joint", merged, args.manifest, spec, root / "joint", epochs=1, batch_size=8, max_batches=1)
    report["joint"] = {"completed": True, "last": result["last"]}
    report["export"] = export_onnx(merged, root / "merged.onnx", spec)
    reference_pack(merged, args.manifest, root / "reference.npz", spec)
    run_onnx(root / "merged.onnx", root / "reference.npz", root / "onnx_outputs.npz")
    report["validation_image_onnx_parity"] = compare_packs(root / "reference.npz", root / "onnx_outputs.npz", spec, args.manifest, logit_atol=1e-4, coordinate_atol=1e-3 if pixel_waypoints(spec) else 5e-6)
    report["passed"] = report["merge"]["passed"] and report["export"]["passed"] and report["validation_image_onnx_parity"]["passed"]
    write_json(root / "verification.json", report)
    print("PC workflow passed={0}; report={1}".format(report["passed"], (root / "verification.json").resolve()))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
