from pathlib import Path
import numpy as np
import torch

from .common import action_conditioned, input_shapes, output_shapes, coordinate_key, coordinate_unit, output_names, digest, file_hash, read_json, require_new, write_json
from .motion import candidates, validate as validate_motions
from .data import validate
from .learning import FrameDataset, infer_dataset, metrics, no_regression
from .model import load_checkpoint, save_checkpoint, state_hash


def merge_heads(backbone, collision, road, output, spec, manifest=None):
    require_new(output)
    model, base = load_checkpoint(backbone, spec)
    a, ma = load_checkpoint(collision, spec)
    b, mb = load_checkpoint(road, spec)
    if base["kind"] != "backbone" or ma["kind"] != "collision" or mb["kind"] != "road":
        raise ValueError("Expected shared backbone, independent collision head, independent road head")
    for rec in (ma, mb):
        if rec["backbone_hash"] != base["backbone_hash"] or rec["source_backbone_hash"] != base["backbone_hash"]:
            raise ValueError("Cannot combine heads from different or fine-tuned backbones")
    model.collision_head.load_state_dict(a.collision_head.state_dict())
    model.road_head.load_state_dict(b.road_head.state_dict())
    model.edge_refiner = b.edge_refiner
    torch.manual_seed(901)
    inputs = [(torch.randn(1, 3, 224, 224),) + ((torch.from_numpy(candidates(spec, state)[None]),) if action_conditioned(spec) else ())
              for state in ([0.,0.], [.08,.6], [.08,-.6])]
    if manifest:
        validate(manifest, spec)
        data = FrameDataset(manifest, spec, "val")
        inputs += [(data[i][0][None],) + ((data[i][1]["motions"][None],) if action_conditioned(spec) else ()) for i in range(min(8, len(data)))]
    max_error = [0.0] * 4
    with torch.inference_mode():
        for x in inputs:
            expected = (a(*x)[0],) + b(*x)[1:]
            actual = model(*x)
            for i, (u, v) in enumerate(zip(expected, actual)):
                max_error[i] = max(max_error[i], float((u - v).abs().max()))
                torch.testing.assert_close(u, v, rtol=1e-5, atol=1e-6)
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    report = {"input_count": len(inputs), "max_absolute_errors": dict(zip(output_names(spec), max_error)), "passed": True}
    save_checkpoint(output, model, spec, "merged", initialization=base["initialization"], source_backbone_hash=base["backbone_hash"], trained_tasks=["collision", "road"],
                    head_sources={"collision": {k: ma[k] for k in ("model_hash", "dataset_version", "split_version", "metrics")}, "road": {k: mb[k] for k in ("model_hash", "dataset_version", "split_version", "metrics")}},
                    merge_parity=report, smoke_limited=ma.get("smoke_limited", False) or mb.get("smoke_limited", False), deployment_ready=False)
    write_json(Path(output).with_suffix(".merge.json"), report)
    return report


def export_onnx(checkpoint, output, spec, allow_untrained=False):
    require_new(output)
    model, record = load_checkpoint(checkpoint, spec)
    if record["kind"] not in ("merged", "joint") and not allow_untrained:
        raise ValueError("Export a merged/joint checkpoint, or explicitly use --allow-untrained for an architecture feasibility test")
    import onnx
    import onnxruntime as ort
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(73)
    x = torch.randn(1, 3, 224, 224)
    motion = torch.from_numpy(candidates(spec, [0.,0.])[None]) if action_conditioned(spec) else None
    args = (x, motion) if action_conditioned(spec) else (x,)
    torch.onnx.export(model, args, str(output), input_names=list(input_shapes(spec)), output_names=list(output_names(spec)),
                      opset_version=12, dynamic_axes=None, do_constant_folding=True, dynamo=False)
    graph = onnx.load(str(output))
    onnx.checker.check_model(graph)
    session = ort.InferenceSession(str(output), providers=["CPUExecutionProvider"])
    max_errors = np.zeros(4)
    with torch.inference_mode():
        for state in ([0.,0.], [.08,.6], [.08,-.6]):
            x = torch.randn(1, 3, 224, 224)
            motion = torch.from_numpy(candidates(spec, state)[None]) if action_conditioned(spec) else None
            args = (x, motion) if action_conditioned(spec) else (x,)
            feed = {name: tensor.numpy() for name, tensor in zip(input_shapes(spec), args)}
            expected = [o.numpy() for o in model(*args)]
            actual = session.run(list(output_names(spec)), feed)
            for i, (a, b) in enumerate(zip(expected, actual)):
                if tuple(b.shape) != output_shapes(spec)[i]:
                    raise ValueError("ONNX output shape mismatch")
                np.testing.assert_allclose(a, b, atol=2e-5, rtol=2e-4)
                max_errors[i] = max(max_errors[i], float(np.max(abs(a - b))))
    meta = {k: v for k, v in record.items() if k != "model_state"}
    meta.update({"onnx_sha256": file_hash(output), "opset": 12, "batch": 1, "input_dtype": "float32", "output_names": list(output_names(spec)), "input_shapes": input_shapes(spec),
                 "onnxruntime_parity": {"passed": True, "max_abs": dict(zip(output_names(spec), max_errors.tolist()))}, "engine_must_be_built_on_target": True})
    write_json(Path(output).with_suffix(".json"), meta)
    return meta["onnxruntime_parity"]


def reference_pack(checkpoint, manifest, output, spec, split="val"):
    require_new(output)
    if Path(output).suffix != ".npz":
        raise ValueError("Reference output must end in .npz")
    validate(manifest, spec)
    model, record = load_checkpoint(checkpoint, spec)
    data = FrameDataset(manifest, spec, split)
    outputs = infer_dataset(model, data)
    inputs = np.stack([data[i][0].numpy() for i in range(len(data))])
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    extra = {"motions": np.asarray([r["motions"] for r in data.rows], dtype=np.float32)} if action_conditioned(spec) else {}
    np.savez_compressed(output, **extra, image=inputs, ids=np.asarray([r["id"] for r in data.rows]), **dict(zip(output_names(spec), outputs)))
    meta = {"contract_hash": digest(spec), "model_hash": record["model_hash"], "ids": [r["id"] for r in data.rows], "split": split, "reference_sha256": file_hash(output), "metrics": metrics(data.rows, outputs, spec)}
    write_json(Path(output).with_suffix(".json"), meta)
    return {"frames": len(data), "path": str(Path(output).resolve())}


def run_onnx(onnx_file, reference, output):
    require_new(output)
    if Path(output).suffix != ".npz":
        raise ValueError("Candidate output must end in .npz")
    import onnxruntime as ort
    pack = np.load(reference, allow_pickle=False)
    model_meta = read_json(Path(onnx_file).with_suffix(".json"))
    ref_meta = read_json(Path(reference).with_suffix(".json"))
    if model_meta["onnx_sha256"] != file_hash(onnx_file) or ref_meta["reference_sha256"] != file_hash(reference):
        raise ValueError("Model/pack fingerprint mismatch")
    if any(model_meta[k] != ref_meta[k] for k in ("contract_hash", "model_hash")):
        raise ValueError("Pack does not belong to this model")
    spec = model_meta["contract"]
    session = ort.InferenceSession(str(onnx_file), providers=["CPUExecutionProvider"])
    collected = [[] for _ in output_names(spec)]
    if action_conditioned(spec):
        validate_motions(pack["motions"], spec, len(pack["image"]))
    for index, x in enumerate(pack["image"]):
        feed = {name: pack[name][index:index+1] for name in input_shapes(spec)}
        for values, prediction in zip(collected, session.run(list(output_names(spec)), feed)):
            values.append(prediction)
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    extra = {"motions": pack["motions"]} if action_conditioned(spec) else {}
    np.savez_compressed(output, **extra, image=pack["image"], ids=pack["ids"], **{k: np.concatenate(v) for k, v in zip(output_names(spec), collected)})
    meta = {k: ref_meta[k] for k in ("model_hash", "contract_hash", "reference_sha256")}
    meta.update({"backend": "ONNXRuntime CPU FP32", "candidate_sha256": file_hash(output)})
    write_json(Path(output).with_suffix(".json"), meta)
    return {"frames": len(pack["ids"]), "backend": meta["backend"], "path": str(output)}


def compare_packs(reference, candidate, spec, manifest=None, logit_atol=0.05, coordinate_atol=0.005):
    a, b = np.load(reference, allow_pickle=False), np.load(candidate, allow_pickle=False)
    ma, mb = read_json(Path(reference).with_suffix(".json")), read_json(Path(candidate).with_suffix(".json"))
    if ma["contract_hash"] != digest(spec) or mb["contract_hash"] != digest(spec) or ma["model_hash"] != mb["model_hash"]:
        raise ValueError("Reference/candidate model or contract differs")
    if ma["reference_sha256"] != file_hash(reference) or mb.get("reference_sha256", ma["reference_sha256"]) != ma["reference_sha256"]:
        raise ValueError("Reference pack fingerprint mismatch")
    if mb.get("candidate_sha256") != file_hash(candidate):
        raise ValueError("Candidate pack fingerprint mismatch")
    if not np.array_equal(a["ids"], b["ids"]) or not np.array_equal(a["image"], b["image"]):
        raise ValueError("Both runs must use the same input tensors and sample IDs")
    if action_conditioned(spec) and not np.array_equal(a["motions"], b["motions"]):
        raise ValueError("Both runs must use identical motion inputs")
    report = {"outputs": {}, "passed": True, "tolerances_status": "initial_unvalidated"}
    for name in output_names(spec):
        if a[name].shape != b[name].shape or not np.isfinite(b[name]).all():
            raise ValueError("Candidate output shape or finiteness mismatch")
        error = abs(a[name] - b[name])
        limit = coordinate_atol if name == coordinate_key(spec) else logit_atol
        passed = bool(np.max(error) <= limit)
        report["outputs"][name] = {"max_abs": float(np.max(error)), "mean_abs": float(np.mean(error)), "limit": limit, "passed": passed}
        report["passed"] &= passed
    if manifest:
        validate(manifest, spec)
        from .common import read_jsonl
        rows = {r["id"]: r for r in read_jsonl(manifest)}
        selected = [rows[str(k)] for k in a["ids"]]
        report["reference_metrics"] = metrics(selected, tuple(a[k] for k in output_names(spec)), spec)
        report["candidate_metrics"] = metrics(selected, tuple(b[k] for k in output_names(spec)), spec)
        report["task_tolerances"] = {"waypoints.mean_l2_" + coordinate_unit(spec): coordinate_atol, "classification_rate_increase": 0.0}
        report["task_non_regression"] = no_regression(report["reference_metrics"], report["candidate_metrics"], "joint", {"waypoints.mean_l2_" + coordinate_unit(spec): coordinate_atol})
        report["passed"] &= report["task_non_regression"]
    return report
