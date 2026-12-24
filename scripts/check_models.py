"""Offline reference parity checks. No model downloads, device drivers or control commands."""
import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SIGNATURES = json.loads((ROOT / "models/manifest.json").read_bytes())


def signature(session, graph):
    contract = SIGNATURES["graphs"][graph]
    for side, entries in (("inputs", session.get_inputs()), ("outputs", session.get_outputs())):
        expected = [(n, SIGNATURES["tensors"][n], "tensor(float)") for n in contract[side]]
        if [(e.name, e.shape, e.type) for e in entries] != expected:
            raise ValueError("Unexpected {} for {}".format(side, graph))


def examples(runtime):
    with np.load(runtime / "reference.npz", allow_pickle=False) as z:
        bgr, logits, steer = (z[k] for k in ("bgr", "logits", "steering"))
    for a, shape, dtype in ((bgr, (3, 224, 224, 3), np.uint8),
                            (logits, (3, 3, 56, 56), np.float32),
                            (steer, (3, 1), np.float32)):
        if a.shape != shape or a.dtype != dtype or not np.isfinite(a).all():
            raise ValueError("Expected the three R12 reference inputs and finite outputs")
    return list(zip(bgr, logits, steer, strict=True))


def compare(expected, actual, atol, rtol=0.):
    if actual.shape != expected.shape or not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ValueError("Invalid result tensor")
    np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol, equal_nan=False)
    return float(np.abs(expected - actual).max())


def r12(runtime):
    from agv_system.edge.rejoin import RejoinModel
    rows = examples(runtime)
    model = RejoinModel(runtime)
    signature(model._session, "road")
    diffs = []
    for frame, labels, turn in rows:
        route, steering = model._raw(frame)
        diffs.append([compare(labels, route, .035, .004),
                      compare(turn, np.array([steering]), .005, .004)])
    return dict(frames=len(rows), max_abs_route=max(x[0] for x in diffs),
                max_abs_steering=max(x[1] for x in diffs))


def experiment(root, graphs=None, shadow=None):
    import torch
    from agv_system.collision.model import load_experiment, LATEST
    from agv_system.collision.evaluate import evaluate_group, prepare, session
    from agv_system.phase11 import stage
    from agv_system.phase11.shadow import Scorer

    torch.set_num_threads(2)
    exp = load_experiment(root)
    runtime = root / LATEST / "runtime"
    rows = examples(runtime)
    tests = [(frame, ego, None, [labels[None], steer[None]])
             for (frame, labels, steer), ego in zip(rows, stage.EXAMPLES, strict=True)]
    with TemporaryDirectory(prefix="jetank-models-") as folder:
        temp = Path(folder)
        if graphs is None:
            image, ego = tests[0][:2]
            inputs = exp.inputs(image, speed_mps=ego[0], yaw_rate_rps=ego[1])
            sessions, _ = prepare(exp, inputs, temp)
            combined = temp / "combined.onnx"
        else:
            combined = graphs / "combined.onnx"
            sessions = {}
            for name in ("road", "collision", "combined"):
                spec = SIGNATURES["graphs"][name]
                path = (runtime if name == "road" else graphs) / (name + ".onnx")
                sessions[name], _ = session(path, spec["inputs"], spec["outputs"])
        for name, runner in sessions.items():
            signature(runner, name)
        result = evaluate_group(exp, sessions, tests)
        if not result["parity"]:
            raise ValueError("6A baseline / shared graph disagreement")
        if shadow is None:
            stage.split(combined, temp, exp.spec)
            stage.check(combined, runtime, temp, exp.spec)
            shadow = temp
        core = stage.session(shadow / "visual.onnx")
        signature(core, "visual")
        head = Scorer(shadow / "scorer.npz")
        if head.names != tuple(a["id"] for a in exp.spec["motion"]["candidates"]):
            raise ValueError("Phase 11 candidate order differs from the V6 contract")
        with np.load(shadow / "expected.npz", allow_pickle=False) as pack:
            np.testing.assert_array_equal(pack["conditions"], stage.EXAMPLES)
            expected = pack["logits"]
        errors = []
        for (bgr, ego, _, _), ref in zip(tests, expected, strict=True):
            image = stage.tensor(bgr)
            x, motions = exp.inputs(bgr, speed_mps=ego[0], yaw_rate_rps=ego[1])
            np.testing.assert_array_equal(image, x.numpy())
            np.testing.assert_array_equal(head.motions(ego), motions.numpy()[0])
            road, turn, logits = sessions["combined"].run(None, {"image": image, "motions": motions.numpy()})
            route, steering, features = core.run(None, {"image": image})
            compare(road, route, 3e-4, 3e-4)
            compare(turn, steering, 1e-5)
            actual = head.logits(features, ego)
            compare(ref, actual, .002)
            errors.append(compare(logits[0], actual, .002))
            np.testing.assert_array_equal(head.states(logits[0]), head.states(actual))
    return dict(epoch=exp.delivery["epoch"], examples=result["conditions"],
                shared_blocks=14, parity=result["parity"], state_disagreements=result["state_disagreements"],
                errors=result["errors"], shadow_max_abs=max(errors), shadow_candidates=16 * len(errors))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--runtime", type=Path, help="R12 runtime only")
    mode.add_argument("--root", type=Path, help="external R12 + Passage epoch 26 asset root")
    cli.add_argument("--graphs", type=Path, help="use archived 6A ONNX instead of a temporary export")
    cli.add_argument("--shadow", type=Path, help="use archived Phase 11 visual/scorer files")
    args = cli.parse_args()
    if args.runtime is not None and (args.graphs or args.shadow):
        cli.error("graph comparison requires --root")
    try:
        if args.root is not None:
            from agv_system.collision.model import LATEST
            runtime = args.root / LATEST / "runtime"
        else:
            runtime = args.runtime
        report = dict(r12=r12(runtime), device_test=False, deployment_ready=False)
        if args.root is not None:
            report["passage"] = experiment(args.root.resolve(), args.graphs, args.shadow)
    except (ImportError, FileNotFoundError, ValueError, AssertionError) as error:
        cli.error(str(error))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
