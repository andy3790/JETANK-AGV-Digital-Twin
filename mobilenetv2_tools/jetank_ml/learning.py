from collections import Counter
from pathlib import Path
import random
import math
import time

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

from .common import action_conditioned, candidate_names, coordinate_key, coordinate_unit, output_names, digest, read_jsonl, require_new, resolve_image, write_json, write_jsonl
from .data import metadata, require_collision_classes, validate
from .losses import multitask_loss
from .model import load_checkpoint, save_checkpoint, state_hash
from .preprocess import preprocess, probabilities


class FrameDataset(Dataset):
    def __init__(self, manifest, spec, split, augment=False):
        self.manifest, self.spec = manifest, spec
        self.rows = [r for r in read_jsonl(manifest) if r["split"] == split]
        self.augment = augment and split == "train"

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(resolve_image(self.manifest, row)) as image:
            image = image.convert("RGB")
            if self.augment:
                image = ImageEnhance.Brightness(image).enhance(random.uniform(0.85, 1.15))
                image = ImageEnhance.Contrast(image).enhance(random.uniform(0.85, 1.15))
                image = ImageEnhance.Color(image).enhance(random.uniform(0.85, 1.15))
                if random.random() < 0.2:
                    image = image.filter(ImageFilter.GaussianBlur(random.uniform(0.1, 0.5)))
            x = torch.from_numpy(preprocess(np.asarray(image), self.spec)[0])
        lab = row["labels"]
        target = {
            "collision": torch.tensor([v if v is not None else 0 for v in lab["collision"]], dtype=torch.long),
            "collision_valid": torch.tensor(lab["collision_valid"], dtype=torch.bool),
            coordinate_key(self.spec): torch.tensor([v if v is not None else [0, 0] for v in lab[coordinate_key(self.spec)]], dtype=torch.float32),
            "waypoint_valid": torch.tensor(lab["waypoint_valid"], dtype=torch.bool),
            "waypoint_visible": torch.tensor([float(v) if v is not None else 0 for v in lab["waypoint_visible"]]),
            "waypoint_visible_valid": torch.tensor(lab["waypoint_visible_valid"], dtype=torch.bool),
            "road_visible": torch.tensor([float(lab["road_visible"] or False)]),
            "road_visible_valid": torch.tensor([lab["road_visible_valid"]], dtype=torch.bool)}
        if action_conditioned(self.spec):
            target["motions"] = torch.tensor(row["motions"], dtype=torch.float32)
        return x, target, row["id"]


def accepted_clear(prob, spec):
    th = spec["thresholds"]
    return (prob[..., 0] >= th["clear_min"]) & (prob[..., 1] <= th["blocked_max"]) & (prob[..., 2] <= th["unknown_max"])


def metrics(rows, outputs, spec):
    probs, xy, pv, rv = probabilities(outputs)
    clear = accepted_clear(probs, spec)
    cm = np.zeros((3, 3), dtype=int)
    blocked = missed = known_clear = stopped = unknown = unsafe_unknown = 0
    errors, visibility_truth, visibility_pred, road_truth, road_pred = [], [], [], [], []
    for j, row in enumerate(rows):
        lab = row["labels"]
        for d in range(len(candidate_names(spec))):
            if lab["collision_valid"][d]:
                truth = lab["collision"][d]
                cm[truth, int(probs[j, d].argmax())] += 1
                blocked += truth == 1
                missed += truth == 1 and bool(clear[j, d])
                known_clear += truth == 0
                stopped += truth == 0 and not bool(clear[j, d])
                unknown += truth == 2
                unsafe_unknown += truth == 2 and bool(clear[j, d])
        for d in range(3):
            if lab["waypoint_valid"][d]:
                errors.append(float(np.linalg.norm(xy[j, d] - lab[coordinate_key(spec)][d])))
            if lab["waypoint_visible_valid"][d]:
                visibility_truth.append(lab["waypoint_visible"][d])
                visibility_pred.append(bool(pv[j, d] >= spec["thresholds"]["waypoint_visible_min"]))
        if lab["road_visible_valid"]:
            road_truth.append(lab["road_visible"])
            road_pred.append(bool(rv[j, 0] >= spec["thresholds"]["road_visible_min"]))
    rate = lambda numerator, denominator: float(numerator / denominator) if denominator else None
    def binary_stats(truth, pred):
        truth, pred = np.asarray(truth, bool), np.asarray(pred, bool)
        return {"count": len(truth), "error_rate": rate(int(np.sum(truth != pred)), len(truth)),
                "false_visible_rate": rate(int(np.sum(~truth & pred)), int(np.sum(~truth))),
                "missed_visible_rate": rate(int(np.sum(truth & ~pred)), int(np.sum(truth)))}
    return {"collision": {"confusion_true_by_pred": cm.tolist(), "blocked_count": int(blocked), "blocked_to_clear_count": int(missed),
                          "blocked_to_clear_rate": rate(missed, blocked), "clear_count": int(known_clear), "false_stop_rate": rate(stopped, known_clear),
                          "unknown_count": int(unknown), "unknown_to_clear_rate": rate(unsafe_unknown, unknown)},
            "waypoints": {"count": len(errors), "mean_l2_" + coordinate_unit(spec): float(np.mean(errors)) if errors else None, "p95_l2_" + coordinate_unit(spec): float(np.percentile(errors, 95)) if errors else None},
            "waypoint_visibility": binary_stats(visibility_truth, visibility_pred), "road_visibility": binary_stats(road_truth, road_pred)}


def infer_dataset(model, dataset, device="cpu", batch_size=16):
    model.to(device).eval()
    collected = [[] for _ in range(4)]
    with torch.inference_mode():
        for x, target, _ in DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0):
            args = (target["motions"].to(device),) if action_conditioned(dataset.spec) else ()
            for values, output in zip(collected, model(x.to(device), *args)):
                values.append(output.cpu().numpy())
    if not collected[0]:
        raise ValueError("Requested evaluation split is empty")
    return tuple(np.concatenate(v, axis=0) for v in collected)


def evaluate(checkpoint, manifest, spec, split="val", device="cpu", output=None, predictions=None):
    validate(manifest, spec)
    meta = metadata(manifest, spec)
    model, artifact = load_checkpoint(checkpoint, spec)
    dataset = FrameDataset(manifest, spec, split)
    outputs = infer_dataset(model, dataset, device)
    report = {"checkpoint_hash": artifact["model_hash"], "contract_hash": digest(spec), "dataset_version": meta["dataset_version"], "split_version": meta["split_version"], "split": split, "trained_tasks": artifact["trained_tasks"],
              "thresholds": spec["thresholds"], "metrics": metrics(dataset.rows, outputs, spec), "groups": {}}
    for key in ("source", "scenario"):
        report["groups"][key] = {}
        for value in sorted(set(r.get(key, "unspecified") for r in dataset.rows)):
            idx = [i for i, r in enumerate(dataset.rows) if r.get(key, "unspecified") == value]
            report["groups"][key][value] = metrics([dataset.rows[i] for i in idx], tuple(o[idx] for o in outputs), spec)
    report["groups"]["obstacle_types"] = {}
    for name in sorted({name for r in dataset.rows for name in r.get("obstacle_types", [])}):
        idx = [i for i, r in enumerate(dataset.rows) if name in r.get("obstacle_types", [])]
        report["groups"]["obstacle_types"][name] = metrics([dataset.rows[i] for i in idx], tuple(o[idx] for o in outputs), spec)
    train_types = {name for r in read_jsonl(manifest) if r["split"] == "train" for name in r.get("obstacle_types", [])}
    report["unseen_obstacle_types"] = sorted(set(report["groups"]["obstacle_types"]) - train_types)
    report["obstacle_group_note"] = "A frame may belong to several obstacle types; group counts overlap. These are frame-level environment slices, not per-object detection metrics."
    report["groups"]["direction"] = {}
    for d, name in enumerate(candidate_names(spec)):
        rows = [dict(r, labels=dict(r["labels"], collision_valid=[bool(v and i == d) for i, v in enumerate(r["labels"]["collision_valid"])])) for r in dataset.rows]
        report["groups"]["direction"][name] = metrics(rows, outputs, spec)["collision"]
    if output:
        write_json(output, report)
    if predictions:
        write_jsonl(predictions, [{"id": row["id"], "motions": row.get("motions"), "outputs": {k: v[i].tolist() for k, v in zip(output_names(spec), outputs)}} for i, row in enumerate(dataset.rows)])
    return report


def no_regression(baseline, candidate, task, tolerance=0.0):
    keys = []
    if task in ("collision", "joint"):
        keys += [("collision", "blocked_to_clear_rate"), ("collision", "false_stop_rate"), ("collision", "unknown_to_clear_rate")]
    if task in ("road", "joint"):
        unit = "px" if "mean_l2_px" in baseline["waypoints"] else "m"
        keys += [("waypoints", "mean_l2_" + unit), ("waypoint_visibility", "error_rate"), ("road_visibility", "false_visible_rate"), ("road_visibility", "missed_visible_rate")]
    observed = False
    for group, key in keys:
        a, b = baseline[group][key], candidate[group][key]
        if a is not None:
            observed = True
            allowed = tolerance.get(group + "." + key, 0.0) if isinstance(tolerance, dict) else tolerance
            if b is None or b > a + allowed:
                return False
    return observed


def train(task, checkpoint, manifest, spec, output_dir, epochs=10, batch_size=16, device="cpu", seed=42, unfreeze_from=14, max_batches=None,
          learning_rate=None, weight_decay=0.01, resume_head=None, progress=None, initial_visual=None):
    require_new(output_dir)
    if epochs < 1 or batch_size < 1 or not math.isfinite(weight_decay) or weight_decay < 0:
        raise ValueError("Positive epochs/batch size and nonnegative weight decay required")
    if learning_rate is not None and (not math.isfinite(learning_rate) or learning_rate <= 0):
        raise ValueError("Learning rate must be finite and positive")
    audit = validate(manifest, spec)
    meta = metadata(manifest, spec)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model, parent = load_checkpoint(checkpoint, spec)
    if task == "joint" and parent["kind"] not in ("merged", "joint"):
        raise ValueError("Joint tuning requires a parity-verified merged checkpoint")
    if task != "joint" and parent["kind"] != "backbone":
        raise ValueError("Independent head training must begin with the shared immutable backbone artifact")
    if initial_visual is not None:
        if task != "collision" or not action_conditioned(spec) or resume_head is not None:
            raise ValueError("Visual initialization requires a fresh action-conditioned collision head")
        model.collision_head.visual.load_state_dict(initial_visual, strict=True)
    if resume_head is not None:
        previous, rec = load_checkpoint(resume_head, spec)
        if task == "joint" or rec["kind"] != task or rec["backbone_hash"] != parent["backbone_hash"] or rec.get("source_backbone_hash") != parent["backbone_hash"]:
            raise ValueError("Resume only the same task head on the unchanged shared backbone")
        getattr(model, task + "_head").load_state_dict(getattr(previous, task + "_head").state_dict())
    training = FrameDataset(manifest, spec, "train", augment=True)
    validation = FrameDataset(manifest, spec, "val")
    def eligible(row):
        l = row["labels"]
        return (task in ("collision", "joint") and any(l["collision_valid"])) or (task in ("road", "joint") and (any(l["waypoint_valid"]) or any(l["waypoint_visible_valid"]) or l["road_visible_valid"]))
    training.rows = [r for r in training.rows if eligible(r)]
    if not training.rows or not any(eligible(r) for r in validation.rows):
        raise ValueError("Training and validation each need valid labels for the requested task")
    if task in ("collision", "joint") and max_batches is None:
        for name, rows in (("train", training.rows), ("val", validation.rows)):
            require_collision_classes(rows, spec, name)
    if task == "joint":
        for rows in (training.rows, validation.rows):
            if not any(any(r["labels"]["collision_valid"]) for r in rows) or not any(any(r["labels"]["waypoint_visible_valid"]) or r["labels"]["road_visible_valid"] for r in rows):
                raise ValueError("Joint training/validation needs both task label families")
    strata = [(r["source"], r.get("scenario", "unspecified"), bool(any(r["labels"]["collision_valid"])), bool(any(r["labels"]["waypoint_visible_valid"]) or r["labels"]["road_visible_valid"])) for r in training.rows]
    frequencies = Counter(strata)
    sources = set(k[0] for k in strata)
    tasks_by_source = {source: set(k[2:] for k in strata if k[0] == source) for source in sources}
    scenarios_by_task = {(k[0], k[2:]): set(v[1] for v in strata if v[0] == k[0] and v[2:] == k[2:]) for k in strata}
    weights = [1.0 / (len(sources) * len(tasks_by_source[k[0]]) * len(scenarios_by_task[(k[0], k[2:])]) * frequencies[k]) for k in strata]
    sampler = WeightedRandomSampler(weights, len(weights), replacement=True, generator=torch.Generator().manual_seed(seed))
    loader = DataLoader(training, batch_size=batch_size, sampler=sampler, num_workers=0)
    model.configure(task, unfreeze_from)
    model.to(device)
    before_hash = state_hash(model.backbone.state_dict())
    config = spec["training"]
    heads = [p for name, p in model.named_parameters() if not name.startswith("backbone.") and p.requires_grad]
    head_lr = learning_rate if learning_rate is not None else config["joint_head_lr"] if task == "joint" else config["head_lr"]
    params = [{"params": heads, "lr": head_lr}]
    if task == "joint":
        params.append({"params": [p for p in model.backbone.parameters() if p.requires_grad], "lr": config["joint_backbone_lr"]})
    optimizer = torch.optim.AdamW(params, weight_decay=weight_decay)
    directory = Path(output_dir)
    directory.mkdir(parents=True)
    baseline = metrics(validation.rows, infer_dataset(model, validation, device), spec)
    selection_baseline = baseline
    history = []
    run = {"task": task, "seed": seed, "epochs": epochs, "batch_size": batch_size, "device": device,
           "learning_rate": head_lr, "weight_decay": weight_decay, "resume_head": str(resume_head) if resume_head else None,
           "bn_statistics": "frozen_in_all_modes", "unfreeze_from": unfreeze_from if task == "joint" else None,
           "sampling": {str(k): v for k, v in frequencies.items()}, "audit": audit, "baseline": baseline,
           "smoke_limited": max_batches is not None}
    if initial_visual is not None:
        run["initial_visual_hash"] = state_hash(model.collision_head.visual.state_dict())
        if run["initial_visual_hash"] != state_hash(initial_visual):
            raise ValueError("Collision visual initialization mismatch")
    write_json(directory / "run.json", run)
    for epoch in range(epochs):
        start = time.perf_counter()
        model.train()
        total, steps = 0.0, 0
        for x, target, _ in loader:
            optimizer.zero_grad(set_to_none=True)
            args = (target["motions"].to(device),) if action_conditioned(spec) else ()
            loss, _ = multitask_loss(model(x.to(device), *args), {k: v.to(device) for k, v in target.items()}, spec, task)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            loss.backward()
            optimizer.step()
            total += float(loss.detach())
            steps += 1
            if progress:
                progress(epoch + 1, steps, len(loader), total / steps, None)
            if max_batches is not None and steps >= max_batches:
                break
        if task != "joint" and state_hash(model.backbone.state_dict()) != before_hash:
            raise AssertionError("Frozen backbone or BN buffer changed")
        current = metrics(validation.rows, infer_dataset(model, validation, device), spec)
        passed = no_regression(selection_baseline, current, task)
        record = {"epoch": epoch + 1, "train_loss": total / max(steps, 1), "validation": current, "passes_non_regression": passed, "seconds": time.perf_counter() - start}
        history.append(record)
        extra = {"initialization": parent["initialization"], "trained_tasks": ["collision", "road"] if task == "joint" else [task], "source_backbone_hash": parent.get("source_backbone_hash", parent["backbone_hash"]), "dataset_version": meta["dataset_version"], "split_version": meta["split_version"], "metrics": current, "thresholds": spec["thresholds"], "epoch": epoch + 1, "smoke_limited": max_batches is not None, "deployment_ready": False}
        save_checkpoint(directory / "last.pt", model, spec, task, **extra)
        if passed:
            save_checkpoint(directory / "candidate.pt", model, spec, task, **extra)
            selection_baseline = current
        write_json(directory / "history.json", history)
        if progress:
            progress(epoch + 1, steps, len(loader), record["train_loss"], record)
        else:
            print("epoch={0} loss={1:.5f} non_regression={2}".format(epoch + 1, record["train_loss"], passed), flush=True)
    return {"directory": str(directory.resolve()), "last": str(directory / "last.pt"), "candidate": str(directory / "candidate.pt") if (directory / "candidate.pt").exists() else None, "baseline": baseline, "last_metrics": history[-1]["validation"], "deployment_ready": False}
