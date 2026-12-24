"""Fine-tune original models on paired simulator images with real-photo replay."""
import argparse
import copy
import json
import os
from pathlib import Path
import platform
import random
import shutil
import subprocess
import time

import numpy as np
import torch
import torchvision
from torch.utils.data import DataLoader, WeightedRandomSampler

from .adaptation_data import load_synthetic, replay_weights, task_rows
from .contract import digest, file_hash
from .data import Photos, ROOT, build_manifest
from .networks import make_model
from .train import evaluate, export_and_check, write


def loader(rows, task):
    return DataLoader(Photos(rows, task), batch_size=16, num_workers=0)


def load_baseline(task, base, device):
    model = make_model(task, pretrained=False)
    model.load_state_dict(torch.load(base / ("best_" + task + ".pth"), map_location="cpu", weights_only=True))
    return model.to(device)


def fine_tune(task, original, synthetic, base, output, settings, device):
    real = {split: [dict(r, domain="real") for r in original["rows"] if r["task"] == task and r["split"] == split]
            for split in ("train", "val", "test")}
    sim = {split: task_rows(synthetic, task, split) for split in ("train", "val", "test")}
    if len(sim["train"]) < 32 or len(sim["val"]) < 8 or len(sim["test"]) < 8:
        raise ValueError("Too few valid projected examples for " + task)
    rows = real["train"] + sim["train"]
    weights = replay_weights(rows, task, settings["real_domain_fraction"])
    sampler = WeightedRandomSampler(weights, settings["samples_per_epoch"], replacement=True,
                                    generator=torch.Generator().manual_seed(settings["seed"]))
    training = DataLoader(Photos(rows, task, augment=True), batch_size=settings["batch_size"], sampler=sampler,
                          num_workers=0, pin_memory=device.type == "cuda")
    validation = {"real": loader(real["val"], task), "synthetic": loader(sim["val"], task)}
    model = load_baseline(task, base, device)
    initial = {name: evaluate(model, data, task, device)[0] for name, data in validation.items()}
    checkpoint = output / ("best_" + task + ".pth")
    shutil.copyfile(base / checkpoint.name, checkpoint)
    best_score = sum(m["loss"] for m in initial.values()) / 2
    best_epoch, best_metrics = 0, initial
    optimizer = (torch.optim.SGD(model.parameters(), lr=settings["collision_lr"], momentum=.9) if task == "collision"
                 else torch.optim.Adam(model.parameters(), lr=settings["road_lr"]))
    criterion = torch.nn.CrossEntropyLoss() if task == "collision" else torch.nn.MSELoss()
    history = []
    started = time.perf_counter()
    for epoch in range(1, settings["epochs"] + 1):
        model.train()
        total, count = 0., 0
        for x, y in training:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            loss.backward()
            optimizer.step()
            total += loss.item() * len(x)
            count += len(x)
        metrics = {name: evaluate(model, data, task, device)[0] for name, data in validation.items()}
        score = sum(m["loss"] for m in metrics.values()) / 2
        if task == "collision":
            eligible = (metrics["real"]["accuracy"] + 1e-6 >= initial["real"]["accuracy"] - settings["max_real_collision_accuracy_drop"]
                        and metrics["synthetic"]["blocked_recall"] >= settings["min_synthetic_blocked_recall"])
        else:
            eligible = metrics["real"]["x_mae_pixels"] <= initial["real"]["x_mae_pixels"] * settings["max_real_road_x_mae_multiplier"]
        if eligible and score < best_score:
            best_score, best_epoch, best_metrics = score, epoch, metrics
            torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, checkpoint)
        row = {"epoch": epoch, "train_loss": total / count, "validation": metrics, "eligible": eligible,
               "selection_score": score, "best_epoch": best_epoch}
        history.append(row)
        write(output / (task + "_history.json"), history)
        if epoch == 1 or epoch % 5 == 0:
            print("ADAPT_EPOCH " + json.dumps(dict(task=task, **row)), flush=True)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    model.cpu().eval()
    del optimizer
    if device.type == "cuda":
        torch.cuda.empty_cache()
    report = {"best_epoch": best_epoch, "checkpoint_sha256": file_hash(checkpoint), "initial_validation": initial,
              "selected_validation": best_metrics, "selection_score": best_score, "real_train": len(real["train"]),
              "synthetic_train": len(sim["train"]), "synthetic_val": len(sim["val"]),
              "train_seconds": time.perf_counter() - started, "baseline_retained": best_epoch == 0}
    return model, report


def test_models(models, base, original, synthetic, output):
    """Called only after both task checkpoints have been selected and frozen."""
    results = {}
    for task in ("collision", "road"):
        rows = {"real": [r for r in original["rows"] if r["task"] == task and r["split"] == "test"],
                "synthetic": task_rows(synthetic, task, "test")}
        results[task] = {}
        old = load_baseline(task, base, "cpu").eval()
        for name, model in (("baseline", old), ("adapted", models[task])):
            results[task][name] = {}
            for domain, values in rows.items():
                metrics, details = evaluate(model, loader(values, task), task, "cpu")
                if task == "collision" and domain == "synthetic":
                    metrics["by_variant"] = {variant: {
                        "count": sum(r["variant"] == variant for r in values),
                        "error_count": sum(d["target"] != d["predicted"] for r, d in zip(values, details) if r["variant"] == variant)}
                        for variant in ("clear", "blocked", "side_object")}
                results[task][name][domain] = metrics
                write(output / (task + "_" + name + "_" + domain + "_predictions.json"),
                      [dict(d, path=r["path"]) for r, d in zip(values, details)])
        del old
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=ROOT / "baseline_training/adaptation_plan.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    settings = plan["training"]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    synthetic = load_synthetic(ROOT / plan["dataset"] / "manifest.json")
    if synthetic["plan_hash"] != digest(plan):
        raise ValueError("The collected dataset does not match the frozen plan")
    if {r["layout_seed"] for r in synthetic["rows"]} & {c["seed"] for c in plan["evaluation"]["cases"]}:
        raise ValueError("A driving evaluation seed was used in the synthetic dataset")
    original = build_manifest()
    frozen = json.loads((ROOT / "baseline_training/original_split.json").read_text())
    if original != frozen:
        raise ValueError("Original dataset/split changed")
    base = ROOT / plan["baseline_run"]
    random.seed(settings["seed"])
    np.random.seed(settings["seed"])
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.manual_seed(settings["seed"])
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(args.device)
    environment = {"python": platform.python_version(), "torch": torch.__version__, "torchvision": torchvision.__version__,
                   "device": str(device), "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
                   "determinism": "fixed seeds, warn_only CUDA adaptive pooling backward"}
    source_hashes = {}
    for path in Path(__file__).parent.glob("*.py"):
        relative = path.relative_to(ROOT)
        frozen_source = output / "source" / relative
        frozen_source.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, frozen_source)
        source_hashes[relative.as_posix()] = file_hash(frozen_source)
    write(output / "settings.json", {"plan": plan, "plan_hash": digest(plan), "environment": environment,
                                      "source_hashes": source_hashes})
    (output / "environment.lock.txt").write_text(subprocess.check_output([os.sys.executable, "-m", "pip", "freeze"], text=True), encoding="utf-8")
    started = time.perf_counter()
    models, selection = {}, {}
    for task in ("collision", "road"):
        models[task], selection[task] = fine_tune(task, original, synthetic, base, output, settings, device)
    write(output / "selection.json", selection)
    results = test_models(models, base, original, synthetic, output)
    combined = copy.deepcopy(original)
    combined["rows"] += synthetic["rows"]
    combined["dataset_hash"] = digest({"real": original["dataset_hash"], "synthetic": synthetic["dataset_hash"]})
    combined["version"] = plan["version"]
    combined["training_scope"] = "Original training photos plus paired synthetic images, equal-domain replay; fixed original holdouts"
    combined["limitations"] += ["Synthetic groups share the same map", "Synthetic labels use estimated geometry; not physical calibration"]
    combined["adaptation"] = {"plan_hash": digest(plan), "base_onnx_sha256": file_hash(base / "export/jetank.onnx"),
                              "synthetic_dataset_hash": synthetic["dataset_hash"], "real_replay_fraction": settings["real_domain_fraction"],
                              "controller_changed": False}
    exported = export_and_check(models["collision"], models["road"], output, combined, selection)
    for row in original["rows"]:
        assert file_hash(ROOT / row["path"]) == row["sha256"]
    summary = {"status": "complete", "environment": environment, "plan": plan, "dataset_hash": combined["dataset_hash"],
               "synthetic_images": len(synthetic["rows"]), "original_photos_unchanged": len(original["rows"]),
               "selection": selection, "test_comparison": results, "export": exported,
               "wall_seconds": time.perf_counter() - started}
    write(output / "results.json", summary)
    print("ADAPT_COMPLETE " + str(output), flush=True)


if __name__ == "__main__":
    main()
