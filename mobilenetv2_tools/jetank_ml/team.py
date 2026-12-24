"""Independent head work and hash-checked exchange. No automatic training."""
import hashlib
import io
import json
import subprocess
import sys
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from .common import ROOT, contract, digest, file_hash, read_json, require_new, write_json
from .model import SharedModel, load_checkpoint, save_checkpoint, state_hash
from .motion import candidates

WORKSPACE = ROOT.parent
REFERENCE = WORKSPACE / "team_tools/reference/release.json"


def load_reference(reference=REFERENCE):
    reference = Path(reference).resolve()
    lock = read_json(reference)
    base = reference.parents[2]
    spec = contract(base / lock["contract_file"])
    path = base / lock["backbone_file"]
    if digest(spec) != lock["contract_hash"] or file_hash(path) != lock["backbone_file_sha256"]:
        raise ValueError("Shared release files changed; restore the supplied reference")
    model, record = load_checkpoint(path, spec)
    if record["kind"] != "backbone" or record["backbone_hash"] != lock["backbone_hash"] or record.get("initialization") != "IMAGENET1K_V2":
        raise ValueError("Expected the locked ImageNet backbone release")
    return model, record, spec, lock, path


def _head(checkpoint, reference=REFERENCE):
    _, base, spec, lock, _ = load_reference(reference)
    model, rec = load_checkpoint(checkpoint, spec)
    if (rec["kind"] not in ("collision", "road") or rec.get("trained_tasks") != [rec["kind"]]
            or rec["backbone_hash"] != base["backbone_hash"] or rec.get("source_backbone_hash") != base["backbone_hash"]):
        raise ValueError("Expected one trained head with the locked, unchanged backbone")
    return model, rec, spec, lock


def new_run(task):
    return ROOT / "runs" / ("team_" + task + "_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))


def train_head(task, manifest, epochs=10, batch_size=16, learning_rate=0.001,
               weight_decay=0.01, device="auto", seed=42, resume_head=None, output=None, reference=REFERENCE,
               progress=None, initial_visual=None):
    if task not in ("collision", "road"):
        raise ValueError("Choose collision or road")
    from .learning import train
    from .notebook import resolve_manifest
    _, _, spec, lock, backbone = load_reference(reference)
    if resume_head is not None and _head(resume_head, reference)[1]["kind"] != task:
        raise ValueError("Resume checkpoint belongs to the other task")
    device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    directory = Path(output) if output else new_run(task)
    result = train(task, backbone, resolve_manifest(manifest), spec, directory, epochs=epochs,
                   batch_size=batch_size, device=device, seed=seed, learning_rate=learning_rate,
                   weight_decay=weight_decay, resume_head=resume_head, progress=progress, initial_visual=initial_visual)
    write_json(directory / "team_release.json", lock)
    return result


def evaluate_head(checkpoint, manifest, split="val", output=None, reference=REFERENCE):
    from .learning import evaluate
    from .notebook import resolve_manifest
    _, rec, spec, _ = _head(checkpoint, reference)
    report = evaluate(checkpoint, resolve_manifest(manifest), spec, split)
    task = rec["kind"]
    keys = ("collision",) if task == "collision" else ("waypoints", "waypoint_visibility", "road_visibility")
    report["metrics"] = {k: report["metrics"][k] for k in keys}
    report["evaluated_task"] = task
    report["scope"] = "single-head labelled simulator/real images; not closed-loop driving"
    # The other untrained head's grouped metrics are not meaningful.
    report.pop("groups", None)
    if output:
        write_json(output, report)
    return report


def export_head(checkpoint, output, reports=(), reference=REFERENCE):
    """Deliver only the learned head, provenance and caller-selected reports."""
    require_new(output)
    model, rec, spec, lock = _head(checkpoint, reference)
    task = rec["kind"]
    weights = {k: v.detach().cpu().clone() for k, v in getattr(model, task + "_head").state_dict().items()}
    payload = dict(format="jetank-head-v1", task=task, head_state=weights,
                   head_hash=state_hash(weights), backbone_hash=rec["backbone_hash"], contract_hash=digest(spec))
    buffer = io.BytesIO()
    torch.save(payload, buffer)
    raw = buffer.getvalue()
    meta = {k: rec.get(k) for k in ("initialization", "dataset_version", "split_version", "metrics", "epoch", "smoke_limited", "diagnostic_fixture")}
    meta.update(format="jetank-head-delivery-v1", task=task, contract_hash=digest(spec),
                backbone_hash=rec["backbone_hash"], release_id=lock["release_id"],
                head_hash=payload["head_hash"], head_file_sha256=hashlib.sha256(raw).hexdigest(),
                source_checkpoint_sha256=file_hash(checkpoint), deployment_ready=False)
    run_file = Path(checkpoint).parent / "run.json"
    if run_file.is_file():
        run = read_json(run_file)
        if run.get("task") != task:
            raise ValueError("Training run task differs from the selected head")
        meta["training_parameters"] = {k: run.get(k) for k in
            ("seed", "epochs", "batch_size", "device", "learning_rate", "weight_decay", "resume_head", "bn_statistics")}
        meta["training_run_sha256"] = file_hash(run_file)
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("head.pt", raw)
        z.writestr("delivery.json", json.dumps(meta, ensure_ascii=False, indent=2))
        for i, path in enumerate(reports):
            z.write(path, "reports/%02d_%s" % (i, Path(path).name))
    return {"path": str(Path(output).resolve()), "sha256": file_hash(output), **meta}


def _read_delivery(path, expected_task, spec, lock):
    with zipfile.ZipFile(path) as z:
        if len(z.namelist()) != len(set(z.namelist())) or z.getinfo("head.pt").file_size > 32 * 1024 * 1024:
            raise ValueError("Invalid head archive")
        raw, meta = z.read("head.pt"), json.loads(z.read("delivery.json"))
    if (meta.get("format") != "jetank-head-delivery-v1" or meta.get("task") != expected_task
            or meta.get("contract_hash") != digest(spec) or meta.get("backbone_hash") != lock["backbone_hash"]
            or meta.get("release_id") != lock["release_id"] or hashlib.sha256(raw).hexdigest() != meta.get("head_file_sha256")):
        raise ValueError("Head task, release or fingerprint mismatch")
    payload = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    if (payload.get("format") != "jetank-head-v1" or payload.get("task") != expected_task
            or payload.get("contract_hash") != digest(spec) or payload.get("backbone_hash") != lock["backbone_hash"]
            or state_hash(payload["head_state"]) != meta.get("head_hash") or payload.get("head_hash") != meta["head_hash"]):
        raise ValueError("Head payload fingerprint mismatch")
    return payload["head_state"], meta


def merge_deliveries(collision, road, output, reference=REFERENCE):
    require_new(output)
    model, base, spec, lock, _ = load_reference(reference)
    sources = {}
    isolated = {}
    for task, path in (("collision", collision), ("road", road)):
        weights, meta = _read_delivery(path, task, spec, lock)
        getattr(model, task + "_head").load_state_dict(weights, strict=True)
        sources[task] = dict(meta, delivery_sha256=file_hash(path))
        isolated[task] = getattr(model, task + "_head")
    # Compare independent heads on identical backbone features to the combined forward.
    errors = np.zeros(4)
    generator = torch.Generator().manual_seed(59)
    with torch.inference_mode():
        for state in ([0., 0.], [.08, .6], [.08, -.6]):
            image = torch.randn(1, 3, 224, 224, generator=generator)
            motions = torch.from_numpy(candidates(spec, state)[None])
            actual = model(image, motions)
            features = model.backbone(image)
            c = isolated["collision"](features, motions)
            r = isolated["road"](features)
            u = torch.sigmoid(r[:, :3])*223.+.5
            expected = (c, torch.stack((u, model.waypoint_rows.expand_as(u)), -1), r[:, 3:6], r[:, 6:7])
            for i, (a, b) in enumerate(zip(actual, expected)):
                torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)
                errors[i] = max(errors[i], float(abs(a-b).max()))
    parity = {"passed": True, "max_absolute_errors": errors.tolist(), "inputs": 3}
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    save_checkpoint(output, model, spec, "merged", initialization=base["initialization"],
                    source_backbone_hash=base["backbone_hash"], trained_tasks=["collision", "road"],
                    head_sources=sources, merge_parity=parity,
                    smoke_limited=any(s.get("smoke_limited", False) for s in sources.values()),
                    diagnostic_fixture=any(s.get("diagnostic_fixture", False) for s in sources.values()),
                    deployment_ready=False, release_id=lock["release_id"])
    write_json(Path(output).with_suffix(".merge.json"), {"parity": parity, "heads": sources})
    return {"checkpoint": str(Path(output).resolve()), "parity": parity}


def export_study(checkpoint, directory, reference=REFERENCE):
    """A labelled single-head study; the peer is constant, never scene truth."""
    from .artifacts import export_onnx
    require_new(directory)
    model, rec, spec, _ = _head(checkpoint, reference)
    task = rec["kind"]
    with torch.no_grad():
        if task == "road":
            layer = model.collision_head.scorer[-1]
            layer.weight.zero_()
            layer.bias.copy_(torch.tensor([12., -12., -12.]))
            scope = "road-only study; assumes every motion clear; collision avoidance disabled"
        else:
            layer = model.road_head.layers[-1]
            layer.weight.zero_()
            layer.bias.copy_(torch.tensor([0., 0., 0., 12., 12., 12., 12.]))
            scope = "collision-only study; fixed centre target; road following disabled"
    directory = Path(directory)
    directory.mkdir(parents=True)
    path = directory / "study.pt"
    save_checkpoint(path, model, spec, "merged", initialization=rec["initialization"],
                    trained_tasks=[task], source_backbone_hash=rec["backbone_hash"],
                    single_head_study=task, limitations=[scope], deployment_ready=False,
                    smoke_limited=rec.get("smoke_limited", False), diagnostic_fixture=rec.get("diagnostic_fixture", False))
    parity = export_onnx(path, directory / "study.onnx", spec)
    return {"model": str((directory / "study.onnx").resolve()), "scope": scope, "parity": parity}


def simulate(model, output, episodes=8, seconds=30, seed=20261116, scenarios=None, renderer="eevee"):
    require_new(output)
    command = [sys.executable, str(WORKSPACE / "virtual_track/launch.py"), "evaluate", "--model", str(Path(model).resolve()),
               "--inference-python", sys.executable, "--output", str(Path(output).resolve()),
               "--episodes", str(episodes), "--seconds", str(seconds), "--seed", str(seed), "--renderer", renderer]
    meta = read_json(Path(model).with_suffix(".json"))
    if meta.get("single_head_study") == "road":
        scenarios = scenarios or ["on_track", "left_departure", "right_departure", "heading_error", "reverse", "lost"]
        if any(s in ("obstacle", "black_distractor") for s in scenarios):
            raise ValueError("Road-only study assumes clear space; select road scenarios")
        config = read_json(WORKSPACE / "virtual_track/config.json")
        config["randomization"]["obstacle_count"] = [0, 0]
        config_path = Path(output).parent / (Path(output).name + "_config.json")
        require_new(config_path)
        write_json(config_path, config)
        command += ["--config", str(config_path.resolve())]
    if scenarios:
        command += ["--scenarios", *scenarios]
    subprocess.run(command, cwd=WORKSPACE, check=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return read_json(Path(output) / "summary.json")
