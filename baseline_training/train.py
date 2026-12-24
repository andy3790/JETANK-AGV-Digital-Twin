"""Train the original notebook architectures on immutable real camera photos."""
import argparse
from datetime import datetime, timezone
import html
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import time

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader
import torchvision

from .contract import OUTPUT_NAMES, contract, digest, file_hash, preprocess
from .data import Photos, ROOT, build_manifest
from .networks import Bundle, make_model


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def evaluate(model, loader, task, device):
    model.eval()
    values, targets = [], []
    with torch.inference_mode():
        for x, y in loader:
            values.append(model(x.to(device)).cpu())
            targets.append(y)
    prediction, target = torch.cat(values), torch.cat(targets)
    if task == "collision":
        probs = prediction.softmax(1)
        labels = prediction.argmax(1)
        confusion = [[int(((target == i) & (labels == j)).sum()) for j in range(2)] for i in range(2)]
        metrics = {"loss": torch.nn.functional.cross_entropy(prediction, target).item(),
                   "accuracy": (labels == target).float().mean().item(),
                   "confusion_actual_rows_predicted_columns_blocked_free": confusion,
                   "blocked_recall": confusion[0][0] / sum(confusion[0]),
                   "free_recall": confusion[1][1] / sum(confusion[1]),
                   "false_free_count": confusion[0][1], "count": len(target)}
        details = [{"target": int(y), "predicted": int(p), "blocked_probability": float(b)}
                   for y, p, b in zip(target, labels, probs[:, 0])]
    else:
        errors = prediction - target
        metrics = {"loss": errors.square().mean().item(), "count": len(target),
                   "x_mae_pixels": errors[:, 0].abs().mean().item() * 112,
                   "y_mae_pixels": errors[:, 1].abs().mean().item() * 112,
                   "x_rmse_pixels": errors[:, 0].square().mean().sqrt().item() * 112,
                   "x_max_error_pixels": errors[:, 0].abs().max().item() * 112}
        details = [{"target_xy": y.tolist(), "predicted_xy": p.tolist(),
                    "x_error_pixels": float(abs(p[0] - y[0]) * 112)} for y, p in zip(target, prediction)]
    return metrics, details


def train_task(task, manifest, output, args, device):
    rows = {split: [r for r in manifest["rows"] if r["task"] == task and r["split"] == split]
            for split in ("train", "val", "test")}
    generator = torch.Generator().manual_seed(args.seed)
    loaders = {split: DataLoader(Photos(items, task, augment=split == "train"),
                                batch_size=args.batch_size, shuffle=split == "train", num_workers=0,
                                generator=generator, pin_memory=device.type == "cuda")
               for split, items in rows.items()}
    model = make_model(task).to(device)
    optimizer = (torch.optim.SGD(model.parameters(), lr=.001, momentum=.9) if task == "collision"
                 else torch.optim.Adam(model.parameters(), lr=.001))
    criterion = torch.nn.CrossEntropyLoss() if task == "collision" else torch.nn.MSELoss()
    initial_val, _ = evaluate(model, loaders["val"], task, device)
    best_loss, best_epoch = float("inf"), None
    history = []
    checkpoint = output / ("best_" + task + ".pth")
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()  # Validation must not update batch-normalization statistics.
        total, count = 0., 0
        for x, y in loaders["train"]:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            loss.backward()
            optimizer.step()
            total += loss.item() * len(x)
            count += len(x)
        val, _ = evaluate(model, loaders["val"], task, device)
        history.append({"epoch": epoch, "train_loss": total / count, "val": val})
        if val["loss"] < best_loss:
            best_loss, best_epoch = val["loss"], epoch
            torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, checkpoint)
        if epoch == 1 or epoch % 5 == 0:
            print(json.dumps({"task": task, **history[-1], "best_epoch": best_epoch}), flush=True)
        write(output / (task + "_history.json"), history)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    # The held-out test set is used only after all epochs and validation selection.
    val, _ = evaluate(model, loaders["val"], task, device)
    test, details = evaluate(model, loaders["test"], task, device)
    for row, item in zip(rows["test"], details):
        item["path"] = row["path"]
    baseline = {"accuracy": .5, "description": "Balanced test: always predict one class"}
    if task == "road":
        mean = np.mean([r["target"] for r in rows["train"]], axis=0)
        target = np.asarray([r["target"] for r in rows["test"]])
        baseline = {"description": "Always predict the training-set mean point", "point": mean.tolist(),
                    "x_mae_pixels": float(np.abs(target[:, 0] - mean[0]).mean() * 112),
                    "y_mae_pixels": float(np.abs(target[:, 1] - mean[1]).mean() * 112)}
    report = {"architecture": "AlexNet" if task == "collision" else "ResNet18", "epochs": args.epochs,
              "optimizer": type(optimizer).__name__, "learning_rate": .001,
              "selection": "minimum validation loss; test not used for selection", "best_epoch": best_epoch,
              "initial_validation": initial_val, "best_validation": val, "test": test,
              "constant_baseline_test": baseline, "test_predictions": details,
              "checkpoint": checkpoint.name, "checkpoint_sha256": file_hash(checkpoint),
              "train_seconds": time.perf_counter() - started}
    write(output / (task + "_metrics.json"), report)
    model.cpu().eval()
    del optimizer
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return model, report


def export_and_check(collision, road, output, manifest, reports):
    import onnxruntime as ort
    export = output / "export"
    export.mkdir()
    path = export / "jetank.onnx"
    bundle = Bundle(collision, road).eval()
    torch.onnx.export(bundle, torch.zeros(1, 3, 224, 224), str(path), input_names=["image"],
                      output_names=OUTPUT_NAMES, opset_version=17, dynamo=False)
    spec = contract()
    metadata = {"format": "jetank-legacy-baseline-v1", "kind": "legacy_baseline", "contract": spec,
                "contract_hash": digest(spec), "onnx_sha256": file_hash(path),
                "dataset_version": manifest["dataset_hash"], "split_version": manifest["version"],
                "smoke_limited": False, "deployment_ready": False,
                "training_scope": manifest.get("training_scope", "150 original real photos; two pretrained notebook architectures"),
                "trained_tasks": ["binary_collision", "image_point_road"],
                "limitations": manifest["limitations"],
                "selected_epochs": {task: r["best_epoch"] for task, r in reports.items()}}
    metadata["model_hash"] = digest({k: v["checkpoint_sha256"] for k, v in reports.items()})
    if "adaptation" in manifest:
        metadata["adaptation"] = manifest["adaptation"]
    write(path.with_suffix(".json"), metadata)
    options = ort.SessionOptions()
    options.intra_op_num_threads, options.inter_op_num_threads = 4, 1
    session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
    max_errors = np.zeros(2)
    count = 0
    for row in manifest["rows"]:
        if row["split"] != "test":
            continue
        with Image.open(ROOT / row["path"]) as image:
            x = preprocess(np.asarray(image.convert("RGB")))
        with torch.inference_mode():
            expected = [y.numpy() for y in bundle(torch.from_numpy(x))]
        actual = session.run(OUTPUT_NAMES, {"image": x})
        for index, (a, b) in enumerate(zip(expected, actual)):
            max_errors[index] = max(max_errors[index], float(np.abs(a - b).max()))
            np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-4)
        count += 1
    report = {"passed": True, "images": count, "provider": "CPUExecutionProvider", "opset": 17,
              "max_abs_error": dict(zip(OUTPUT_NAMES, max_errors.tolist())),
              "atol": 1e-4, "rtol": 1e-4, "onnx_sha256": metadata["onnx_sha256"]}
    write(export / "verification.json", report)
    return report


def render_report(output, result):
    body = ['<!doctype html><meta charset="utf-8"><title>Original-photo baseline</title>',
            '<style>body{font:16px sans-serif;max-width:1100px;margin:32px auto;background:#f6f7fa} '
            '.grid{display:flex;flex-wrap:wrap;gap:14px}.card{background:white;padding:12px;width:224px} '
            'svg{display:block}pre{white-space:pre-wrap}</style>',
            '<h1>원본 사진 초기 모델 평가</h1><p>실사진 홀드아웃 평가이며, 실차·가상 완주 성능과 구분합니다. '
            '도로 목표점: 초록 = 정답, 빨강 = 예측. 원본 사진 파일은 변경하지 않았습니다.</p>']
    for task, report in result["tasks"].items():
        body += ['<h2>' + report["architecture"] + '</h2><pre>' + html.escape(json.dumps(
            {k: report[k] for k in ("best_epoch", "test", "constant_baseline_test")}, indent=2)) + '</pre><div class="grid">']
        for prediction in report["test_predictions"]:
            source = os.path.relpath(ROOT / prediction["path"], output).replace("\\", "/")
            if task == "road":
                circles = ''.join('<circle cx="%.2f" cy="%.2f" r="5" fill="none" stroke="%s" stroke-width="2"/>'
                                  % ((point[0] + 1) * 112, (point[1] + 1) * 112, color)
                                  for point, color in ((prediction["target_xy"], "lime"), (prediction["predicted_xy"], "red")))
                visual = '<svg width="224" height="224"><image href="%s" width="224" height="224"/>%s</svg>' % (html.escape(source), circles)
                label = '가로 오차 %.1f px' % prediction["x_error_pixels"]
            else:
                visual = '<img width="224" height="224" src="%s">' % html.escape(source)
                label = '정답 %s / 예측 %s<br>blocked %.3f' % (
                    ["blocked", "free"][prediction["target"]], ["blocked", "free"][prediction["predicted"]], prediction["blocked_probability"])
            body.append('<div class="card">' + visual + label + '</div>')
        body.append('</div>')
    (output / "index.html").write_text(''.join(body), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20261114)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 2:
        parser.error("Positive epochs and batch size >= 2 are required")
    output = (args.output or ROOT / "mobilenetv2_tools/runs" / datetime.now().strftime("real_baseline_%Y%m%d_%H%M%S")).resolve()
    output.mkdir(parents=True, exist_ok=False)
    os.environ["TORCH_HOME"] = str(ROOT / ".runtime/torch")
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    # Original AlexNet's adaptive pooling backward has no deterministic CUDA
    # implementation. Keep its architecture and report best-effort reproducibility.
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device))
    manifest = build_manifest()
    write(output / "manifest.json", manifest)
    environment = {"python": platform.python_version(), "torch": torch.__version__, "torchvision": torchvision.__version__,
                   "device": str(device), "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
                   "cuda_runtime": torch.version.cuda, "seed": args.seed,
                   "deterministic_algorithms": "warn_only; adaptive_avg_pool2d CUDA backward is nondeterministic",
                   "cudnn_deterministic": True, "tf32": False}
    write(output / "settings.json", {"arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                                      "environment": environment, "started_utc": datetime.now(timezone.utc).isoformat(),
                                      "source_hashes": {p.relative_to(ROOT).as_posix(): file_hash(p) for p in sorted(Path(__file__).parent.glob("*.py"))}})
    (output / "environment.lock.txt").write_text(subprocess.check_output([os.sys.executable, "-m", "pip", "freeze"], text=True), encoding="utf-8")
    print("TRAIN_OUTPUT " + str(output), flush=True)
    print(json.dumps(environment), flush=True)
    models, reports = {}, {}
    started = time.perf_counter()
    for task in ("collision", "road"):
        models[task], reports[task] = train_task(task, manifest, output, args, device)
    exported = export_and_check(models["collision"], models["road"], output, manifest, reports)
    # Re-read every original image to prove that training did not mutate data.
    for row in manifest["rows"]:
        if file_hash(ROOT / row["path"]) != row["sha256"]:
            raise ValueError("An original photo changed during training")
    result = {"status": "complete", "scope": "real_photo_holdout_same_capture_sessions", "environment": environment,
              "dataset_hash": manifest["dataset_hash"], "counts": manifest["counts"],
              "limitations": manifest["limitations"], "original_photos_unchanged": len(manifest["rows"]),
              "tasks": reports, "export": exported, "wall_seconds": time.perf_counter() - started}
    write(output / "results.json", result)
    render_report(output, result)
    print("TRAIN_COMPLETE " + str(output), flush=True)


if __name__ == "__main__":
    main()
