"""Maintainer-only: reuse verified ImageNet features; do not train/download."""
import argparse
import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "mobilenetv2_tools"))
from jetank_ml.common import contract, digest, file_hash, require_new, write_json
from jetank_ml.model import SharedModel, load_checkpoint, save_checkpoint, state_hash


def create(source, destination=ROOT / "team_tools/reference"):
    destination = Path(destination)
    require_new(destination / "release.json")
    require_new(destination / "shared_backbone_v6.pt")
    previous, meta = load_checkpoint(source)
    if meta["kind"] != "backbone" or meta.get("initialization") != "IMAGENET1K_V2" or meta.get("trained_tasks"):
        raise ValueError("Use the original unmodified ImageNet backbone artifact")
    spec = contract(ROOT / "mobilenetv2_tools/configs/contract_motion_v6.json")
    torch.manual_seed(20261116)
    model = SharedModel(spec).eval()
    model.backbone.load_state_dict(previous.backbone.state_dict(), strict=True)
    assert state_hash(model.backbone.state_dict()) == meta["backbone_hash"]
    destination.mkdir(parents=True, exist_ok=True)
    path = destination / "shared_backbone_v6.pt"
    rec = save_checkpoint(path, model, spec, "backbone", initialization="IMAGENET1K_V2",
                          trained_tasks=[], deployment_ready=False, training_executed=False)
    lock = {"release_id": "jetank-team-v6-20261116", "contract_file": "mobilenetv2_tools/configs/contract_motion_v6.json",
            "contract_hash": digest(spec), "backbone_file": "team_tools/reference/shared_backbone_v6.pt",
            "backbone_file_sha256": file_hash(path), "backbone_hash": rec["backbone_hash"],
            "model_hash": rec["model_hash"], "source_checkpoint_sha256": file_hash(source),
            "initialization": "ImageNet features reused; v6 heads initialized once and untrained",
            "training_executed": False, "freeze_backbone": True, "freeze_batchnorm": True}
    write_json(destination / "release.json", lock)
    return lock


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    print(create(p.parse_args().source))
