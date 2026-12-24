"""Strict, offline loading of the two independent baselines and their shared graph."""
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from mobilenetv2_tools.jetank_ml.common import contract, digest, file_hash, read_json
from mobilenetv2_tools.jetank_ml.learning import accepted_clear
from mobilenetv2_tools.jetank_ml.model import load_checkpoint, state_hash
from mobilenetv2_tools.jetank_ml.motion import candidates
from mobilenetv2_tools.jetank_ml.preprocess import preprocess
from mobilenetv2_tools.jetank_ml.team import _read_delivery

TREE = Path(__file__).resolve().parents[2]
PASSAGE = Path("deliverables/JETANK_Collision_Passage_V6")
HANDOFF = Path("pjt8_road_head/JETANK_Log_Handoff_2026-11-27")
LATEST = HANDOFF / "versions/12_rejoin_priority"
HEAD_SHA = "d7c7e1a548bc87a3fbaf612c73c8d16161453d47685fa631f409eb672b5fc038"
ROAD_SHA = "5c8b85acb1a97e71574479f465ec99642074c84da1a7a756cc76a025a2f90509"
ONNX_SHA = "e1564a4cf68338d6c2f6af08098e61d0545b1ae865039025469864abfc9d3199"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def road_classes():
    # Original training scripts import each other by bare name. Keep this local to loading.
    previous = sys.path[:]
    try:
        sys.path.insert(0, str(TREE / "team_tools"))
        from image_follow_mix import ImageRoad, MixedPreview
        from train_image_follow import normalize
        for name in ("image_follow_mix", "train_image_follow", "train_field_mask"):
            require(Path(sys.modules[name].__file__).resolve() == TREE / "team_tools" / (name + ".py"),
                    "Road code must come from this worktree")
        return ImageRoad, MixedPreview, normalize
    finally:
        sys.path[:] = previous


def load_head(path, spec, lock, module):
    with ZipFile(path, "r") as archive:
        require(archive.getinfo("head.pt").file_size <= 32 * 1024**2, "Oversize head")
        require(sha256(archive.read("head.pt")).hexdigest() == HEAD_SHA, "Wrong Passage head.pt")
    # Team loader checks duplicate members, task, release, contract, backbone and both hashes.
    state, meta = _read_delivery(path, "collision", spec, lock)
    require(meta["epoch"] == 26 and meta["head_file_sha256"] == HEAD_SHA
            and meta["smoke_limited"] is False and not meta["diagnostic_fixture"],
            "Expected trained Passage epoch 26")
    module.load_state_dict(state, strict=True)
    require(state_hash(module.state_dict()) == meta["head_hash"], "Loaded head hash mismatch")
    require(module.normalization.tolist() == np.float32(spec["motion"]["normalization"]).tolist(),
            "Motion normalization drift")
    return meta


class CollisionOnly(nn.Module):
    """Use the original V6 visual and action paths without its unused waypoint head."""
    def __init__(self, reference):
        super().__init__()
        self.backbone = reference.backbone
        self.head = reference.collision_head

    def forward(self, image, motions):
        return self.head(self.backbone(image), motions)


class Combined(nn.Module):
    def __init__(self, road, collision):
        super().__init__()
        # BN running statistics and counters are part of this equality check.
        require(state_hash(road.features.state_dict()) == state_hash(collision.backbone[:14].state_dict()),
                "ImageRoad and V6 blocks 0..13 differ")
        self.road = deepcopy(road)
        self.tail = deepcopy(collision.backbone[14:])
        self.head = deepcopy(collision.head)
        self.requires_grad_(False).eval()

    def forward(self, image, motions):
        features = [F.avg_pool2d(image, 4)]
        x = image
        for i, block in enumerate(self.road.features):
            x = block(x)
            if i == 3:
                features.append(x)
            elif i in (6, 13):
                features.append(F.interpolate(x, scale_factor=2 if i == 6 else 4, mode="nearest"))
        route = self.road.decode(torch.cat(features, dim=1))
        turn = self.road.preview(F.avg_pool2d(image, 8))
        return route, turn, self.head(self.tail(x), motions)


def decisions(logits, spec):
    """Return per-candidate states. Refused low-confidence clear is unknown."""
    x = np.asarray(logits, dtype=np.float64)
    require(x.ndim == 3 and x.shape[1:] == (16, 3) and np.isfinite(x).all(), "Invalid V6 logits")
    exp = np.exp(x - x.max(axis=-1, keepdims=True))
    prob = exp / exp.sum(axis=-1, keepdims=True)
    return np.where(accepted_clear(prob, spec), "clear",
                    np.where(prob.argmax(-1) == 1, "blocked", "unknown"))


@dataclass
class Experiment:
    root: Path
    spec: dict
    delivery: dict
    evidence: dict
    road: nn.Module
    collision: CollisionOnly
    combined: Combined

    def inputs(self, bgr, *, speed_mps, yaw_rate_rps):
        image = preprocess(bgr, self.spec, color="BGR")
        motions = candidates(self.spec, [speed_mps, yaw_rate_rps])[None]
        return torch.from_numpy(image), torch.from_numpy(motions)

    @torch.inference_mode()
    def predict(self, bgr, *, speed_mps, yaw_rate_rps):
        """One offline observation. No implicit zero speed and no PWM interface."""
        args = self.inputs(bgr, speed_mps=speed_mps, yaw_rate_rps=yaw_rate_rps)
        route, turn, logits = [t.numpy() for t in self.combined(*args)]
        require(np.isfinite(route).all() and np.isfinite(turn).all(), "Invalid road outputs")
        return dict(route_logits=route, steering=turn, collision_logits=logits,
                    motions=args[1].numpy(), states=decisions(logits, self.spec))


def load_experiment(root):
    root = Path(root).resolve()
    runtime = root / LATEST / "runtime"
    track = root / HANDOFF / "models/track_follow"
    release = TREE / "team_tools/reference/release.json"
    lock = read_json(release)
    spec = contract(TREE / lock["contract_file"])
    # Large untracked data file only. All Python code and configuration are from TREE.
    backbone = root / "jetank_road" / lock["backbone_file"]
    archive = root / PASSAGE / "collision_head.zip"
    road_pt = track / "road_following_auto.pt"
    onnx = runtime / "road.onnx"
    pack = runtime / "reference.npz"
    paths = [release, TREE / lock["contract_file"], backbone, archive, road_pt, onnx,
             track / "auto_candidate.json", runtime / "drive.json", pack]
    hashes = {str(p): file_hash(p) for p in paths}
    require(digest(spec) == lock["contract_hash"] and hashes[str(backbone)] == lock["backbone_file_sha256"],
            "V6 contract or shared checkpoint mismatch")
    reference, record = load_checkpoint(backbone, spec)
    require(record["kind"] == "backbone" and record["initialization"] == "IMAGENET1K_V2"
            and record["model_hash"] == lock["model_hash"] and record["backbone_hash"] == lock["backbone_hash"],
            "Wrong V6 reference")
    delivery = load_head(archive, spec, lock, reference.collision_head)
    collision = CollisionOnly(reference).requires_grad_(False).eval()

    auto = read_json(track / "auto_candidate.json")["sha256"]
    drive = read_json(runtime / "drive.json")
    require(hashes[str(road_pt)] == auto[road_pt.name] == ROAD_SHA
            and hashes[str(onnx)] == auto["auto_track.onnx"] == drive["model_sha256"] == ONNX_SHA
            and hashes[str(pack)] == drive["files"][pack.name], "Road model or runtime reference mismatch")
    saved = torch.load(road_pt, map_location="cpu", weights_only=True)
    require(saved["architecture"] == "ImageRoad-mixed-v1" and saved["arc_weight"] == .38,
            "Unexpected steering preview")
    ImageRoad, MixedPreview, _ = road_classes()
    road = ImageRoad(record)
    road.preview = MixedPreview(saved["arc_weight"])
    road.load_state_dict(saved["model_state"], strict=True)
    road.requires_grad_(False).eval()
    require(state_hash(road.state_dict()) == state_hash(saved["model_state"]), "Loaded road state differs")

    combined = Combined(road, collision)
    loaded = state_hash(combined.head.state_dict())
    require(loaded == delivery["head_hash"], "Combined head hash mismatch")
    evidence = dict(files=hashes, release_id=lock["release_id"], contract_hash=digest(spec),
                    backbone_hash=state_hash(collision.backbone.state_dict()),
                    shared_hash=state_hash(road.features.state_dict()), shared_tensors=len(road.features.state_dict()),
                    arc_weight=road.preview.weight, road_tensors=len(road.state_dict()),
                    task=delivery["task"], epoch=delivery["epoch"], head_file_sha256=HEAD_SHA,
                    head_hash=loaded, head_tensors=len(combined.head.state_dict()))
    return Experiment(root, spec, delivery, evidence, road, collision, combined)
