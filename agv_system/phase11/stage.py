"""Build a new, isolated TensorRT visual model and V6 scorer from the 6A export."""
import argparse
import ast
import json
from pathlib import Path

import numpy as np

from agv_system.edge.rejoin import MEAN, STD
from agv_system.jetson.bundle import ROOT, compatible, hardware_source
from mobilenetv2_tools.jetank_ml.motion import candidates, names
from .shadow import Scorer

SPEC = ROOT.parent / "mobilenetv2_tools/configs/contract_motion_v6.json"
VISUAL = "/head/visual/visual.4/Relu_output_0"
EXAMPLES = ((0., 0.), (.08, .6), (.16, -.4))


def session(path):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def tensor(bgr):
    rgb = (bgr[:, :, ::-1].astype(np.float32) / 255. - MEAN) / STD
    return np.ascontiguousarray(rgb.transpose(2, 0, 1)[None])


def split(combined, out, spec):
    import onnx
    from onnx import numpy_helper

    net = onnx.load(str(combined))
    arrays = {v.name: numpy_helper.to_array(v) for v in net.graph.initializer}
    weights = [arrays[node.input[1]] for node in net.graph.node if
               node.op_type == "MatMul" and node.name.startswith("/head/scorer/")]
    w1, w2 = weights
    if spec["states"] != ["clear", "blocked", "unknown"]:
        raise ValueError("unexpected V6 class order")
    np.testing.assert_array_equal(arrays["head.normalization"],
                                  np.float32(spec["motion"]["normalization"]))
    th = spec["thresholds"]
    np.savez(out / "scorer.npz", actions=candidates(spec, (0., 0.))[:, :3], names=names(spec),
             norm=arrays["head.normalization"], w1=w1, w2=w2, b1=arrays["head.scorer.0.bias"],
             b2=arrays["head.scorer.2.bias"],
             limits=[th["clear_min"], th["blocked_max"], th["unknown_max"]])
    # Keep the original shared convolution blocks and both road outputs. Remove
    # motion broadcast/Expand from the TensorRT 7 graph, not from V6 scoring.
    net = onnx.shape_inference.infer_shapes(net)
    core = onnx.utils.Extractor(net).extract_model(["image"], ["route_logits", "steering", VISUAL])
    for v in core.graph.output:
        if v.name == VISUAL:
            v.name = "visual"
    for node in core.graph.node:
        if VISUAL in node.output:
            node.output[list(node.output).index(VISUAL)] = "visual"
    onnx.checker.check_model(core)
    onnx.save(core, str(out / "visual.onnx"))


def check(combined, runtime, out, spec):
    full, core = session(combined), session(out / "visual.onnx")
    head = Scorer(out / "scorer.npz")
    expected = []
    with np.load(runtime / "reference.npz", allow_pickle=False) as examples:
        for bgr, ego in zip(examples["bgr"], EXAMPLES, strict=True):
            image = tensor(bgr)
            road, turn, logits = full.run(None, {"image": image, "motions": candidates(spec, ego)[None]})
            route, steer, visual = core.run(["route_logits", "steering", "visual"], {"image": image})
            np.testing.assert_allclose(route, road, rtol=3e-4, atol=3e-4)
            np.testing.assert_allclose(steer, turn, rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(head.logits(visual, ego), logits[0], rtol=0, atol=.002)
            expected.append(logits[0])
    np.savez(out / "expected.npz", conditions=EXAMPLES, logits=expected)


def nano_source(runtime):
    src = hardware_source(runtime)
    old = "if self.engine.num_bindings == 3:"
    if src.count(old) != 1:
        raise ValueError("review the R12 tensor bindings")
    src = src.replace(old, "shapes['visual'] = (1, 128)\n        if self.engine.num_bindings == 4:")
    ast.parse(src, feature_version=(3, 6))
    return src


def build(combined, runtime, out):
    out.mkdir(parents=True, exist_ok=False)
    spec = json.loads(SPEC.read_text(encoding="utf8"))
    split(combined, out, spec)
    check(combined, runtime, out, spec)
    package = out / "agv_system"
    for module in ("phase11/__init__", "phase11/shadow", "phase11/nano",
                   "areas/observer", "missions/junction"):
        path = package / (module + ".py")
        path.parent.mkdir(parents=True, exist_ok=True)
        src = (ROOT / (module + ".py")).read_text(encoding="utf8")
        if module == "areas/observer":
            src = src.replace("Pixel = tuple[int, int]", "Pixel = tuple")
        path.write_text(compatible(src, module), encoding="utf8")
    (package / "phase11/vision.py").write_text(nano_source(runtime), encoding="utf8")
    print("PASS split road, steering, 48 candidate scores", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("combined", type=Path)
    p.add_argument("runtime", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    build(a.combined, a.runtime, a.out)
