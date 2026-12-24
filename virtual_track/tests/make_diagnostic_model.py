"""Constant-output ONNX test fixture. NOT a learned or usable driving model."""
import argparse
from pathlib import Path
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / "mobilenetv2_tools"))
from jetank_ml.common import contract, OUTPUT_NAMES, OUTPUT_SHAPES, digest, file_hash, write_json


def create(path):
    path = Path(path)
    if path.exists() or path.with_suffix(".json").exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    outputs = [np.array([[[12., -12., -12.]] * 3], np.float32),
               np.array([[[.18, 0], [.27, 0], [.36, 0]]], np.float32),
               np.full((1, 3), 12., np.float32), np.full((1, 1), 12., np.float32)]
    nodes = [helper.make_node("Constant", [], [name], value=numpy_helper.from_array(value)) for name, value in zip(OUTPUT_NAMES, outputs)]
    graph = helper.make_graph(nodes, "TEST_ONLY_constant_forward", [helper.make_tensor_value_info("image", TensorProto.FLOAT, [1, 3, 224, 224])],
                              [helper.make_tensor_value_info(name, TensorProto.FLOAT, shape) for name, shape in zip(OUTPUT_NAMES, OUTPUT_SHAPES)])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 12)], ir_version=9)
    onnx.checker.check_model(model)
    onnx.save(model, path)
    spec = contract()
    write_json(path.with_suffix(".json"), {"format": "jetank-checkpoint-v1", "kind": "merged", "contract": spec,
               "contract_hash": digest(spec), "onnx_sha256": file_hash(path), "model_hash": "TEST_ONLY_CONSTANT_FORWARD",
               "smoke_limited": True, "deployment_ready": False, "trained_tasks": [],
               "diagnostic_fixture": "Ignores the image and always predicts clear straight travel. NOT LEARNED."})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    create(parser.parse_args().output)
