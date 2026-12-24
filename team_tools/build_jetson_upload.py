"""Package the registered EdgeCorner release for the Nano. Run with the PC project Python."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


RUNTIME = Path(__file__).resolve().with_name("jetson_upload")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export_core(source, out):
    model = onnx.load(source)
    names = {"image": "image", "/edge_refiner/Concat_output_0": "edge_crops",
             "/road_head/layers/layers.5/Gemm_output_0": "global_logits",
             "/edge_refiner/summary/summary.5/Gemm_output_0": "edge_logits"}
    shapes = [(1, 3, 224, 224), (2, 3, 72, 80), (1, 7), (2, 3)]
    bindings = [helper.make_tensor_value_info(key, TensorProto.FLOAT, shape)
                for key, shape in zip(names.values(), shapes)]
    needed = set(list(names)[2:])
    inputs = set(list(names)[:2])
    selected = []
    for node in reversed(model.graph.node):
        if any(key in needed - inputs for key in node.output):
            selected.append(copy.deepcopy(node))
            needed.update(node.input)
    for node in selected:
        for field in (node.input, node.output):
            for i, name in enumerate(field):
                field[i] = names.get(name, name)
    weights = [v for v in model.graph.initializer if v.name in needed]
    graph = helper.make_graph(selected[::-1], "jetank_edge_core", bindings[:2], bindings[2:], weights)
    core = helper.make_model(graph, opset_imports=model.opset_import, ir_version=model.ir_version)
    onnx.checker.check_model(core)
    onnx.save(core, out / "road_core.onnx")
    tables = {v.name.removeprefix("model.edge_refiner.").replace(".", "_"): numpy_helper.to_array(v)
              for v in model.graph.initializer if v.name.startswith(("model.edge_refiner.stripe.",
                                                                     "model.edge_refiner.boundary."))}
    tables["waypoint_rows"] = np.array([200.5, 140.5, 80.5], dtype=np.float32)
    np.savez_compressed(out / "edge_geometry.npz", **tables)


def package(kit, output, junction_weights=None):
    selection = json.loads((kit / "reports/selection.json").read_text(encoding="utf-8"))
    reference = json.loads((kit / "models/road_field_fp32.reference.json").read_text(encoding="utf-8"))
    model = kit / "models/road_field_fp32.onnx"
    policy = kit / "field/road_policy.zip"
    atlas = kit / "steering/original_mat.npz"
    if (digest(model) != reference["onnx_sha256"] or digest(model) != selection["model"]
            or digest(policy) != selection["controller_archive"] or digest(atlas) != selection["map"]):
        raise ValueError("Model, controller or teaching atlas differs from the selected release")
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(output.parent)) as tmp:
        out = Path(tmp) / "upload"
        out.mkdir()
        export_core(model, out)
        for name in ("road_control.py", "road_log.py", "road_clips.py"):
            shutil.copyfile(kit / "field" / name, out / name)
        for name in ("road_lab.py", "edge_runtime.py", "jetank_setup.py", "JETANK_Drive.ipynb"):
            shutil.copyfile(RUNTIME / name, out / name)
        shutil.copyfile(policy, out / policy.name)
        shutil.copyfile(atlas, out / atlas.name)
        reference.update(settings=selection["settings"], file_sha256={
            name: digest(out / name) for name in ("road_core.onnx", "edge_geometry.npz", policy.name, atlas.name)})
        if junction_weights is not None:
            files = ["junction_control.py", "junction_policy.py", "junction_stripe.py"]
            for name in files:
                shutil.copyfile(RUNTIME / name, out / name)
            shutil.copyfile(junction_weights, out / "junction_servo.npz")
            files.extend(["junction_servo.npz", "jetank_setup.py", "road_lab.py"])
            reference["file_sha256"].update({name: digest(out / name) for name in files})
            reference["junction"] = {"id": "yellow_outer_rgb_v1", "directions": ["forward", "reverse"],
                                      "weights": "junction_servo.npz", "original_mat_only": True}
        (out / "road_field_fp32.reference.json").write_text(json.dumps(reference, indent=2) + "\n", encoding="utf-8")
        out.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kit", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--junction-weights", type=Path)
    args = parser.parse_args()
    package(args.kit.resolve(), args.output.resolve(), args.junction_weights)
