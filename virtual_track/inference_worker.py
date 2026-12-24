"""External Python inference process. Protocol: JSON lines containing RGB and optional two-value ego velocity."""
import argparse
import base64
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "mobilenetv2_tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from baseline_training import contract as legacy
from jetank_ml.common import action_conditioned, input_shapes, output_shapes, OUTPUT_SHAPES, output_names as contract_outputs, validate_contract, digest, file_hash, read_json
from jetank_ml.preprocess import preprocess


class Predictor:
    def __init__(self, model_path, threads=4):
        path = Path(model_path).resolve()
        self.preprocess, self.output_shapes = preprocess, OUTPUT_SHAPES
        if path.suffix.lower() == ".onnx":
            import onnxruntime as ort
            meta = read_json(path.with_suffix(".json"))
            self.spec = meta["contract"]
            if meta.get("contract_hash") != digest(self.spec) or meta.get("onnx_sha256") != file_hash(path):
                raise ValueError("ONNX/metadata fingerprint mismatch; use the matching exported JSON")
            is_legacy = meta.get("format") == "jetank-legacy-baseline-v1" and meta.get("kind") == "legacy_baseline"
            if is_legacy:
                if self.spec != legacy.contract():
                    raise ValueError("Unsupported legacy baseline contract")
                self.preprocess, self.output_shapes = legacy.preprocess, legacy.OUTPUT_SHAPES
                output_names = legacy.OUTPUT_NAMES
            elif meta.get("kind") not in ("merged", "joint") or meta.get("format") != "jetank-checkpoint-v1":
                raise ValueError("Expected an exported JETANK merged/joint model")
            else:
                validate_contract(self.spec)
                output_names = contract_outputs(self.spec)
                self.output_shapes = output_shapes(self.spec)
            options = ort.SessionOptions()
            options.intra_op_num_threads = threads
            options.inter_op_num_threads = 1
            self.session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
            inputs = self.session.get_inputs()
            expected_inputs = {"image": (1,3,224,224)} if is_legacy else input_shapes(self.spec)
            if ({node.name: tuple(node.shape) for node in inputs} != expected_inputs
                    or any(node.type != "tensor(float)" for node in inputs)):
                raise ValueError("Unexpected model inputs")
            nodes = self.session.get_outputs()
            if [n.name for n in nodes] != list(output_names) or [tuple(n.shape) for n in nodes] != list(self.output_shapes):
                raise ValueError("Unexpected ONNX output contract")
            self.run = lambda x, motions=None: self.session.run(list(output_names),
                {"image": x, **({"motions": motions} if motions is not None else {})})
            runtime = "onnxruntime " + ort.__version__ + " CPU"
        elif path.suffix.lower() == ".pt":
            import torch
            from jetank_ml.model import load_checkpoint
            torch.set_num_threads(threads)
            model, meta = load_checkpoint(path)
            if meta.get("kind") not in ("merged", "joint"):
                raise ValueError("Select a merged/joint checkpoint")
            self.spec = meta["contract"]
            self.output_shapes = output_shapes(self.spec)
            def run(x, motions=None):
                with torch.inference_mode():
                    return [v.numpy() for v in model(torch.from_numpy(x), *((torch.from_numpy(motions),) if motions is not None else ()))]
            self.run = run
            runtime = "torch " + torch.__version__ + " CPU"
        else:
            raise ValueError("Select an exported .onnx + .json pair or merged/joint .pt")
        if meta.get("kind") == "legacy_baseline":
            self.metadata = {k: meta.get(k) for k in ("kind", "model_hash", "contract_hash", "dataset_version", "split_version", "smoke_limited", "deployment_ready", "trained_tasks", "limitations", "training_scope")}
            self.metadata.update(path=str(path), file_sha256=file_hash(path), runtime=runtime)
            return
        if self.spec.get("schema_version") not in ("jetank-multitask-v1", "jetank-multitask-v2") or self.spec.get("preprocess_version") != "rgb224-full-frame-fisheye-v1":
            raise ValueError("Unsupported model contract/preprocessing version")
        if self.spec.get("directions") != ["left", "straight", "right"] or self.spec.get("states") != ["clear", "blocked", "unknown"]:
            raise ValueError("Unexpected direction/state ordering")
        inp = self.spec["input"]
        if (inp["width"], inp["height"], inp["color"], inp["lens"], inp["mirror"], inp["resize"]) != (224, 224, "RGB", "retain_fisheye", False, "reject_non_224"):
            raise ValueError("Unsupported camera/preprocessing contract")
        validate_contract(self.spec)
        self.metadata = {k: meta.get(k) for k in ("kind", "model_hash", "contract_hash", "dataset_version", "split_version", "smoke_limited", "deployment_ready", "trained_tasks", "diagnostic_fixture", "single_head_study", "limitations")}
        self.metadata.update(path=str(path), file_sha256=file_hash(path), runtime=runtime)

    def predict(self, rgb, ego_state=None):
        from jetank_ml.motion import candidates
        self.last_motions = candidates(self.spec, ego_state) if action_conditioned(self.spec) else None
        started = time.perf_counter()
        outputs = self.run(self.preprocess(rgb, self.spec),
                           self.last_motions[None] if self.last_motions is not None else None)
        if len(outputs) != len(self.output_shapes) or any(np.asarray(o).shape != shape or not np.isfinite(o).all() for o, shape in zip(outputs, self.output_shapes)):
            raise ValueError("Model returned invalid or non-finite outputs")
        return outputs, (time.perf_counter() - started) * 1000


def emit(value):
    print(json.dumps(value, ensure_ascii=True, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--road-dt", type=float)
    args = parser.parse_args()
    try:
        if not 1 <= args.threads <= 32:
            raise ValueError("threads must be 1..32")
        predictor = Predictor(args.model, args.threads)
        road = None
        if args.road_dt is not None:
            from rejoin import RoadFollower, profile_directory
            if (predictor.metadata.get("single_head_study") != "collision"
                    or "motion" not in predictor.spec or args.road_dt != .1):
                raise ValueError("Expected collision study at a supported camera interval")
            road = RoadFollower(profile_directory(), args.road_dt)
            predictor.metadata.update(**road.info, limitations=[
                "Two independent models. Rejoin steering is mapped to v6 motion candidates in simulation.",
                "No hardware access. Virtual track response is uncalibrated."])
        emit({"type": "ready", "protocol": 1, "metadata": predictor.metadata, "contract": predictor.spec})
        while True:
            line = sys.stdin.readline(300000)
            if not line:
                return 0
            request = json.loads(line)
            if set(request) - {"id", "rgb", "ego_state"}:
                raise ValueError("Only RGB and ego velocity are allowed across the model boundary")
            raw = base64.b64decode(request["rgb"], validate=True)
            if len(raw) != 224 * 224 * 3:
                raise ValueError("Invalid RGB frame size")
            rgb = np.frombuffer(raw, dtype=np.uint8).reshape(224, 224, 3)
            outputs, elapsed = predictor.predict(rgb, request.get("ego_state"))
            start = time.perf_counter()
            road_result = road.predict(rgb) if road else None
            if road:
                elapsed += (time.perf_counter()-start)*1000
            emit({"type": "prediction", **({"road":road_result} if road else {}), "id": request["id"], "outputs": [o.tolist() for o in outputs], "inference_ms": elapsed,
                  "motions": predictor.last_motions.tolist() if predictor.last_motions is not None else None})
    except Exception as exc:
        emit({"type": "error", "error": type(exc).__name__ + ": " + str(exc)})
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
