"""Train the v6 road head on cached CUDA features and select on disjoint validation layouts."""
import argparse
from collections import Counter
import math
from pathlib import Path
import random
import sys

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "mobilenetv2_tools"))

from jetank_ml.common import file_hash, require_new, write_json
from jetank_ml.data import validate, metadata
from jetank_ml.learning import FrameDataset, metrics
from jetank_ml.model import load_checkpoint, save_checkpoint, state_hash
from jetank_ml.team import export_study, load_reference


def unique_frames(manifest, spec, split):
    dataset = FrameDataset(manifest, spec, split)
    unique = {}
    for row in dataset.rows:
        unique.setdefault(row["image_sha256"], row)
    dataset.rows = list(unique.values())
    return dataset


def cache_features(backbone, frames, batches, augmentations, mirror=False):
    """Generate deterministic image views before optimizing the frozen-backbone head."""
    n = len(frames)
    count = (1 + augmentations) * (2 if mirror else 1)
    features = torch.empty((count, n, 1280, 7, 7), device="cuda")
    labels = {}
    with torch.no_grad():
        for view in range(1 + augmentations):
            frames.augment = view > 0
            offset = 0
            for image, target, _ in DataLoader(frames, batch_size=batches, shuffle=False):
                image = image.to("cuda")
                end = offset + len(image)
                features[view, offset:end] = backbone(image)
                if mirror:
                    features[view + 1 + augmentations, offset:end] = backbone(image.flip(-1))
                if view == 0:
                    for name in ("waypoints_px", "waypoint_valid", "waypoint_visible", "waypoint_visible_valid",
                                 "road_visible", "road_visible_valid"):
                        labels.setdefault(name, []).append(target[name])
                offset = end
            print("FEATURES", view + 1, "/", 1 + augmentations, "images", n, flush=True)
    frames.augment = False
    return features, {name: torch.cat(parts).cuda() for name, parts in labels.items()}


def domain(row):
    name = row.get("environment_profile", "")
    if not name:
        return "initial"
    if name.startswith(("cycle_", "followup_random_", "focus_cycle_")):
        if "tile" in name:
            return "cycle_tile"
        return "cycle_wood" if "wood" in name else "changed"
    if name.startswith("focus_"):
        return "junction"
    return "changed"


def score_groups(model, features, rows, spec):
    with torch.no_grad():
        parts = [model.road_outputs(batch) for batch in features.split(96)]
        road = tuple(torch.cat(value).cpu().numpy() for value in zip(*parts))
    collision = np.zeros((len(rows), len(spec["motion"]["candidates"]), 3), dtype=np.float32)
    keys = ("waypoints", "waypoint_visibility", "road_visibility")
    # The new validation loops have their own seeds and floor/light strata.
    subsets = {domain(row) for row in rows}
    subsets.update(("fresh_cycle_wood", "fresh_cycle_tile"))
    results = {}
    for name in sorted(subsets):
        if name.startswith("fresh_"):
            indices = [i for i, row in enumerate(rows) if row.get("environment_profile") == f"focus_{name[6:]}_val"]
        else:
            indices = [i for i, row in enumerate(rows) if domain(row) == name]
        if indices:
            stats = metrics([rows[i] for i in indices], tuple(x[indices] for x in (collision, *road)), spec)
            results[name] = {key: stats[key] for key in keys}
    return results


def mean_px(metrics):
    return metrics["waypoints"]["mean_l2_px"]


def errors(metrics, key):
    m = metrics[key]
    return round(m["count"] * m["error_rate"])


def ranking(stats, reference, prior):
    initial, ref = stats["initial"], reference["initial"]
    protected = (mean_px(initial) <= mean_px(ref) + 1
                 and initial["waypoints"]["p95_l2_px"] <= ref["waypoints"]["p95_l2_px"] + 2
                 and errors(initial, "waypoint_visibility") <= errors(ref, "waypoint_visibility") + 1
                 and errors(initial, "road_visibility") <= errors(ref, "road_visibility"))
    loops = [mean_px(stats[name]) for name in ("cycle_wood", "cycle_tile", "fresh_cycle_wood", "fresh_cycle_tile")]
    road_regressions = sum(max(0, errors(m, "road_visibility") - errors(prior[name], "road_visibility") - 1)
                           for name, m in stats.items() if name != "initial")
    score = (not protected, road_regressions, max(0., max(loops) - 13),
             .73 * float(np.mean(loops)) + .27 * mean_px(stats["junction"]), max(loops),
             mean_px(stats["initial"]))
    return score, protected


def road_loss(prediction, labels, indices, mirrored, beta):
    xy, visible_logits, road_logit = prediction
    valid = labels["waypoint_valid"][indices]
    truth = labels["waypoints_px"][indices, :, 0]
    truth = torch.where(mirrored[:, None], 224. - truth, truth)
    xerr = F.smooth_l1_loss(xy[..., 0], truth, beta=beta, reduction="none")
    coordinate = (xerr * valid).sum() / valid.sum().clamp_min(1) / 24.
    point_mask = labels["waypoint_visible_valid"][indices]
    point_loss = F.binary_cross_entropy_with_logits(visible_logits, labels["waypoint_visible"][indices], reduction="none")
    road_mask = labels["road_visible_valid"][indices]
    visible_loss = F.binary_cross_entropy_with_logits(road_logit, labels["road_visible"][indices], reduction="none")
    return (coordinate + .30 * (point_loss * point_mask).sum() / point_mask.sum().clamp_min(1)
            + .24 * (visible_loss * road_mask).sum() / road_mask.sum().clamp_min(1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("resume", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--epochs", type=int, default=42)
    parser.add_argument("--seed", type=int, default=4821)
    args = parser.parse_args()
    args.output = args.output.resolve()
    if args.epochs < 1 or not torch.cuda.is_available():
        parser.error("Training requires a positive epoch count and CUDA")
    require_new(args.output / "training")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    _, _, spec, release, _ = load_reference()
    if validate(args.manifest, spec)["counts"]["waypoints"] == 0:
        raise ValueError("The manifest must contain observable road waypoints")
    meta = metadata(args.manifest, spec)
    resume, previous = load_checkpoint(args.resume, spec)
    reference, ref_record = load_checkpoint(args.reference, spec)
    assert previous["trained_tasks"] == ref_record["trained_tasks"] == ["road"]
    assert previous["backbone_hash"] == ref_record["backbone_hash"] == release["backbone_hash"]
    (args.output / "training").mkdir(parents=True)
    train, val = (unique_frames(args.manifest, spec, split) for split in ("train", "val"))
    train_features, labels = cache_features(resume.backbone.cuda(), train, 40, 2, mirror=True)
    val_features, _ = cache_features(resume.backbone, val, 48, 0)
    base = score_groups(resume.cuda(), val_features[0], val.rows, spec)
    protected = score_groups(reference.cuda(), val_features[0], val.rows, spec)
    initial_weights = {key: value.clone() for key, value in resume.road_head.state_dict().items()}
    del reference
    resume.configure("road")
    resume.train()
    keys = [(domain(row), row.get("scenario", "unknown").endswith("lost")) for row in train.rows]
    frequency = Counter(keys)
    variants = {
        "balanced": (8., .00032, {"initial": .25, "changed": .10, "junction": .20, "cycle_wood": .23, "cycle_tile": .22}),
        "cycles": (5., .00024, {"initial": .21, "changed": .09, "junction": .17, "cycle_wood": .28, "cycle_tile": .25}),
    }
    checkpoint = args.output / "training/road_following.pt"
    history = []
    best = None
    batch_size = 96
    first_mirrored_view = len(train_features) // 2
    steps = math.ceil(len(train) * 1.6 / batch_size)
    for variant, (beta, lr, shares) in variants.items():
        resume.road_head.load_state_dict(initial_weights)
        optimizer = torch.optim.AdamW(resume.road_head.parameters(), lr=lr, weight_decay=.012)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=.000045)
        weights = torch.tensor([shares[key] * (.12 if lost else .88) / frequency[key, lost]
                                for key, lost in keys], device="cuda")
        for epoch in range(1, args.epochs + 1):
            epoch_loss = torch.zeros((), device="cuda")
            for _ in range(steps):
                indices = torch.multinomial(weights, batch_size, replacement=True)
                views = torch.randint(len(train_features), (batch_size,), device="cuda")
                features = train_features[views, indices]
                optimizer.zero_grad(set_to_none=True)
                loss = road_loss(resume.road_outputs(features), labels, indices, views >= first_mirrored_view, beta)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(resume.road_head.parameters(), 4.)
                optimizer.step()
                epoch_loss += loss.detach()
            schedule.step()
            if not torch.isfinite(epoch_loss):
                raise ValueError("Non-finite road-head training loss")
            stats = score_groups(resume, val_features[0], val.rows, spec)
            score, passes = ranking(stats, protected, base)
            entry = {"variant": variant, "epoch": epoch, "score": list(score), "initial_guard": passes,
                     "loss": float(epoch_loss / steps), "metrics": stats}
            history.append(entry)
            if best is None or score < tuple(best["score"]):
                best = entry
                assert state_hash(resume.backbone.state_dict()) == release["backbone_hash"]
                save_checkpoint(checkpoint, resume, spec, "road", initialization=previous["initialization"],
                                trained_tasks=["road"], source_backbone_hash=release["backbone_hash"],
                                dataset_version=meta["dataset_version"], split_version=meta["split_version"],
                                metrics=stats, thresholds=spec["thresholds"], epoch=epoch,
                                smoke_limited=False, deployment_ready=False)
                print("SELECTABLE", variant, epoch, score, flush=True)
            if epoch % 6 == 0:
                print("EPOCH", variant, epoch, {k: round(mean_px(v), 2) for k, v in stats.items()}, flush=True)
    assert best is not None
    write_json(args.output / "selection.json", {
        "checkpoint": checkpoint.relative_to(ROOT).as_posix(), "checkpoint_sha256": file_hash(checkpoint),
        "prior_checkpoint_sha256": file_hash(args.resume), "reference_checkpoint_sha256": file_hash(args.reference),
        "backbone_hash": release["backbone_hash"], "selected_epoch": best["epoch"], "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__, "cuda": torch.version.cuda, "seed": args.seed, "epochs_per_variant": args.epochs,
        "cached_training_views": len(train_features), "batch_size": batch_size, "variants": variants,
        "train_images": len(train), "val_images": len(val), "selection": best,
        "validation_previous": base, "validation_reference": protected,
    })
    write_json(args.output / "training/history.json", history)
    print("SELECTED", best["variant"], best["epoch"], best["score"], flush=True)
    write_json(args.output / "study_export.json", export_study(checkpoint, args.output / "study"))


if __name__ == "__main__":
    main()
