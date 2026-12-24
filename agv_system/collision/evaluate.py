"""Run the frozen epoch-26 comparison on CPU. Produces no deployment configuration."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import platform
from zipfile import ZipFile

import numpy as np
import onnx
import onnxruntime as ort
import PIL
import torch
import torchvision

from mobilenetv2_tools.jetank_ml.common import file_hash, write_json
from .model import LATEST, PASSAGE, decisions, load_experiment, require, road_classes
from .samples import LAB, TEST, datasets, read_bgr

INPUTS = {"image": (1, 3, 224, 224), "motions": (1, 16, 5)}
OUTPUTS = {"route_logits": (1, 3, 56, 56), "steering": (1, 1), "collision_logits": (1, 16, 3)}
# FP32 parity gates, independent of the probability thresholds.
ATOL = dict(route_logits=3e-4, steering=1e-5, collision_logits=2e-3)
RTOL = dict(route_logits=3e-4, steering=0., collision_logits=0.)


def session(path, inputs, outputs):
    graph = onnx.load(path)
    onnx.checker.check_model(graph)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    runner = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    for actual, names, shapes in [(runner.get_inputs(), inputs, INPUTS), (runner.get_outputs(), outputs, OUTPUTS)]:
        require([(t.name, tuple(t.shape), t.type) for t in actual] ==
                [(n, shapes[n], "tensor(float)") for n in names], f"Bad ONNX signature in {path}")
    return runner, sum(n.op_type == "Conv" for n in graph.graph.node)


def prepare(exp, args, out):
    onnx_files = {"road": exp.root / LATEST / "runtime/road.onnx",
                  "collision": out / "collision.onnx", "combined": out / "combined.onnx"}
    outputs = {"road": list(OUTPUTS)[:2], "collision": ["collision_logits"], "combined": list(OUTPUTS)}
    sessions, evidence = {}, {}
    for name, path in onnx_files.items():
        inputs = ["image"] if name == "road" else list(INPUTS)
        if name != "road":
            torch.onnx.export(getattr(exp, name), args, str(path), input_names=inputs,
                              output_names=outputs[name], opset_version=12, dynamo=False)
        sessions[name], count = session(path, inputs, outputs[name])
        evidence[name] = dict(path=str(path), sha256=file_hash(path), convolutions=count)
    return sessions, evidence


def count_blocks(net, args):
    calls = Counter()
    blocks = list(net.road.features) + list(net.tail)
    handles = [layer.register_forward_hook(lambda *_, index=i: calls.update([index]))
               for i, layer in enumerate(blocks)]
    try:
        with torch.inference_mode():
            net(*args)
    finally:
        for hook in handles:
            hook.remove()
    require(calls == Counter(range(19)), "Expected exactly one call per backbone block")
    return [calls[i] for i in range(19)]


def score(target, logits, spec):
    states = decisions(logits, spec)
    require(states.shape == target.shape, "Target shape mismatch")
    valid = target >= 0
    raw = logits.argmax(-1)
    count = np.count_nonzero

    def fraction(event, population):
        return [int(count(event & population)), int(count(population))]

    return dict(missed=fraction(states == "clear", target == 1),
                false_stop=fraction(states != "clear", target == 0),
                decision_unknown=fraction(states == "unknown", valid),
                argmax_unknown=fraction(raw == 2, valid),
                truth_unknown=fraction(target == 2, valid),
                unknown_to_clear=fraction(states == "clear", target == 2),
                masked=[int(count(~valid)), int(target.size)],
                confusion_true_by_argmax=np.bincount(3 * target[valid] + raw[valid],
                                                     minlength=9).reshape(3, 3).tolist())


def compare(errors, key, expected, actual, names, exact=False):
    require(len(expected) == len(actual) == len(names), "Unexpected number of outputs")
    for name, a, b in zip(names, expected, actual):
        require(a.shape == b.shape == OUTPUTS[name] and np.isfinite(a).all() and np.isfinite(b).all(),
                f"Bad {key} {name}")
        entry = errors.setdefault(key, {}).setdefault(name, dict(max_abs=0., outside_tolerance=0))
        delta = abs(a - b)
        entry["max_abs"] = max(entry["max_abs"], float(delta.max()))
        limit = 0 if exact else ATOL[name] + RTOL[name] * abs(a)
        entry["outside_tolerance"] += int(np.count_nonzero(delta > limit))


@torch.inference_mode()
def evaluate_group(exp, sessions, samples):
    normalize = road_classes()[2]
    errors, truth, predictions, ort_predictions = {}, [], [], []
    count = changed = 0
    for bgr, ego, target, reference in samples:
        image, motions = exp.inputs(bgr, speed_mps=ego[0], yaw_rate_rps=ego[1])
        feed = dict(image=image.numpy(), motions=motions.numpy())
        require(np.array_equal(normalize(bgr[None, :, :, ::-1]), feed["image"]), "Preprocessing drift")
        alone = [v.numpy() for v in exp.road(image)] + [exp.collision(image, motions).numpy()]
        joint = [v.numpy() for v in exp.combined(image, motions)]
        alone_ort = sessions["road"].run(None, {"image": feed["image"]}) + sessions["collision"].run(None, feed)
        joint_ort = sessions["combined"].run(None, feed)
        compare(errors, "torch_alone_joint", alone, joint, OUTPUTS, exact=True)
        compare(errors, "onnx_alone_joint", alone_ort, joint_ort, OUTPUTS)
        compare(errors, "alone_torch_onnx", alone, alone_ort, OUTPUTS)
        compare(errors, "joint_torch_onnx", joint, joint_ort, OUTPUTS)
        if reference is not None:
            compare(errors, "runtime_pack_joint", reference, joint[:2], list(OUTPUTS)[:2])
        states = decisions(joint[2], exp.spec)
        changed += int(np.count_nonzero((states != decisions(joint_ort[2], exp.spec)) |
                                        (states != decisions(alone_ort[2], exp.spec))))
        if target is not None:
            truth.append(target)
            predictions.append(joint[2][0])
            ort_predictions.append(joint_ort[2][0])
        count += 1
    require(count > 0, "Empty evaluation")
    result = dict(conditions=count, state_disagreements=[changed, 16 * count], errors=errors)
    if truth:
        result["torch"] = score(np.stack(truth), np.stack(predictions), exp.spec)
        result["onnx"] = score(np.stack(truth), np.stack(ort_predictions), exp.spec)
    result["parity"] = changed == 0 and all(e["outside_tolerance"] == 0
                                             for comparison in errors.values() for e in comparison.values())
    return result


def labelled(path, rows):
    with ZipFile(path, "r") as archive:
        for row in rows:
            yield read_bgr(archive.read(row.name)), row.ego, row.target, None


def replay(exp, log):
    # Camera pixels only. Cycle counterfactual V6 states, never use a logged PWM as velocity.
    for folder in sorted((exp.root / LATEST / "sessions").iterdir()):
        if not folder.is_dir():
            continue
        path, = folder.glob("*.clips.zip")
        with ZipFile(path, "r") as archive:
            names = sorted(n for n in archive.namelist() if n.endswith(".png"))
            states = exp.spec["motion"]["label_states"]
            for idx, ego in zip(np.linspace(0, len(names) - 1, len(states), dtype=int), states):
                raw = archive.read(names[idx])
                log.append(dict(path=str(path), member=names[idx], sha256=sha256(raw).hexdigest(), ego=ego))
                yield read_bgr(raw), ego, None, None
    require(len(log) == 30, "Expected five frames from each of six latest sessions")


def run(root, out):
    torch.set_num_threads(2)
    exp = load_experiment(root)
    groups, sources = datasets(exp)
    runtime = exp.root / LATEST / "runtime"
    with np.load(runtime / "reference.npz", allow_pickle=False) as pack:
        frames = [(bgr, (0., 0.), None, [mask[None], turn[None]])
                  for bgr, mask, turn in zip(pack["bgr"], pack["logits"], pack["steering"])]
    args = exp.inputs(frames[0][0], speed_mps=0., yaw_rate_rps=0.)
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    sessions, exported = prepare(exp, args, out)
    log, results = [], {}
    report = dict(inputs=exp.evidence, sources=sources, graphs=exported, output_shapes=OUTPUTS,
                  block_calls=count_blocks(exp.combined, args), atol=ATOL, rtol=RTOL,
                  thresholds=exp.spec["thresholds"], replay_inputs=log, results=results,
                  runtime=dict(python=platform.python_version(), torch=str(torch.__version__),
                               torchvision=torchvision.__version__, numpy=np.__version__, pillow=PIL.__version__,
                               onnx=onnx.__version__, ort=ort.__version__, device="cpu", threads=2),
                  deployment_ready=False)
    folder = exp.root / PASSAGE
    for name, samples in [("runtime_reference", frames), ("camera_replay", replay(exp, log)),
                          ("corridor_test", labelled(folder / TEST, groups["corridor"])),
                          ("gap_merge_val", labelled(folder / LAB, groups["val"]))]:
        result = evaluate_group(exp, sessions, samples)
        results[name] = result
        print(name, json.dumps(result), flush=True)
    report["parity"] = all(r["parity"] for r in results.values())
    write_json(out / "report.json", report)
    require(report["parity"], "Parity failed, inspect report.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="New experiment directory under artifacts")
    options = parser.parse_args()
    run(options.root, options.out)
