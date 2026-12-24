"""Python 3.6+ / TensorRT 8 binding API. Imports no PyTorch or TorchVision."""
from pathlib import Path
import platform
import subprocess
import sys
import time
import numpy as np

from .common import action_conditioned, input_shapes, output_shapes, output_names, validate_contract, digest, file_hash, read_json, require_new, write_json


def probe():
    report = {"python": sys.version, "platform": platform.platform(), "machine": platform.machine()}
    for name in ("numpy", "cv2", "tensorrt", "pycuda", "jetbot"):
        try:
            if name == "jetbot":
                import importlib.util
                report[name] = "installed (not imported)" if importlib.util.find_spec(name) is not None else "not installed"
                continue
            module = __import__(name)
            report[name] = str(getattr(module, "__version__", "installed"))
        except ImportError:
            report[name] = "not installed"
    for path in ("/etc/nv_tegra_release", "/proc/device-tree/model", "/sys/class/thermal/thermal_zone0/temp"):
        p = Path(path)
        if p.exists():
            report[path] = p.read_text(errors="replace").strip("\x00\n")
    try:
        run = subprocess.run(["dpkg-query", "-W", "nvidia-jetpack", "libnvinfer8", "libnvinfer7"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=10)
        report["packages"] = run.stdout.decode(errors="replace")
    except (OSError, subprocess.TimeoutExpired):
        pass
    return report


def build_engine(onnx_file, output, workspace_mb=256):
    require_new(output)
    import tensorrt as trt
    if not 7 <= int(trt.__version__.split(".")[0]) < 9:
        raise ValueError("This Nano runner targets the TensorRT 7/8 binding API; inspect the target environment")
    meta = read_json(Path(onnx_file).with_suffix(".json"))
    if file_hash(onnx_file) != meta["onnx_sha256"]:
        raise ValueError("ONNX fingerprint mismatch")
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(Path(onnx_file).read_bytes()):
        raise ValueError("ONNX parser failed: " + "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    if not builder.platform_has_fast_fp16:
        raise ValueError("Target has no fast FP16 support")
    config = builder.create_builder_config()
    config.max_workspace_size = int(workspace_mb) * 1024 * 1024
    config.set_flag(trt.BuilderFlag.FP16)
    if hasattr(builder, "build_serialized_network"):
        serialized = builder.build_serialized_network(network, config)
    else:
        engine = builder.build_engine(network, config)
        serialized = engine.serialize() if engine else None
    if serialized is None:
        raise ValueError("TensorRT engine build failed")
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_bytes(bytes(serialized))
    meta.update({"engine_sha256": file_hash(output), "engine_environment": probe(), "precision": "FP16 enabled; bindings inspected at runtime", "workspace_mb": workspace_mb})
    write_json(Path(output).with_suffix(".json"), meta)
    return {"engine": str(output), "environment": meta["engine_environment"]}


class TRTRunner:
    def __init__(self, engine_path):
        import tensorrt as trt
        import pycuda.driver as cuda
        import pycuda.autoinit  # Target GPU context is owned by this process.
        self.trt, self.cuda = trt, cuda
        self.meta = read_json(Path(engine_path).with_suffix(".json"))
        if file_hash(engine_path) != self.meta["engine_sha256"]:
            raise ValueError("Engine fingerprint mismatch")
        validate_contract(self.meta["contract"])
        self.spec = self.meta["contract"]
        self.output_names = output_names(self.spec)
        self.input_shapes = input_shapes(self.spec)
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(Path(engine_path).read_bytes())
        if self.engine is None:
            raise ValueError("Cannot deserialize engine on this hardware/runtime")
        self.context = self.engine.create_execution_context()
        self.stream = cuda.Stream()
        self.bindings, self.buffers = [], {}
        for i in range(self.engine.num_bindings):
            name = self.engine.get_binding_name(i)
            shape = tuple(self.engine.get_binding_shape(i))
            if any(v <= 0 for v in shape):
                raise ValueError("Only fixed batch-one engines are supported")
            dtype = np.dtype(trt.nptype(self.engine.get_binding_dtype(i)))
            if dtype not in (np.dtype("float32"), np.dtype("float16")):
                raise ValueError("Only FP32/FP16 bindings are supported")
            host = cuda.pagelocked_empty(int(np.prod(shape)), dtype)
            device = cuda.mem_alloc(host.nbytes)
            self.buffers[name] = (host, device, shape, self.engine.binding_is_input(i))
            self.bindings.append(int(device))
        if set(self.buffers) != set(self.input_shapes) | set(self.output_names):
            raise ValueError("Unexpected engine bindings")
        for name, shape in self.input_shapes.items():
            if self.buffers[name][2] != shape or not self.buffers[name][3]:
                raise ValueError("Input binding contract mismatch")
        for name, shape in zip(self.output_names, output_shapes(self.spec)):
            if self.buffers[name][2] != shape or self.buffers[name][3]:
                raise ValueError("Output binding contract mismatch")

    def __call__(self, image, motions=None):
        feed = {"image": image}
        if action_conditioned(self.spec):
            from .motion import validate
            feed["motions"] = validate(motions, self.spec, batch=1)
        elif motions is not None:
            raise ValueError("Image-only engine does not accept motions")
        for name, shape in self.input_shapes.items():
            value = np.asarray(feed[name])
            if value.shape != shape or not np.isfinite(value).all():
                raise ValueError("Expected finite fixed-shape input: " + name)
            host, device, _, _ = self.buffers[name]
            np.copyto(host, value.ravel(), casting="same_kind")
            self.cuda.memcpy_htod_async(device, host, self.stream)
        if not self.context.execute_async_v2(bindings=self.bindings, stream_handle=self.stream.handle):
            raise RuntimeError("TensorRT execution failed")
        for name in self.output_names:
            out_host, out_device, _, _ = self.buffers[name]
            self.cuda.memcpy_dtoh_async(out_host, out_device, self.stream)
        self.stream.synchronize()
        return tuple(self.buffers[name][0].reshape(self.buffers[name][2]).astype(np.float32, copy=True) for name in self.output_names)


def run_pack(engine, reference, output, warmup=20, repeats=5):
    require_new(output)
    if Path(output).suffix != ".npz":
        raise ValueError("Candidate output must end in .npz")
    runner = TRTRunner(engine)
    pack = np.load(reference, allow_pickle=False)
    meta = read_json(Path(reference).with_suffix(".json"))
    if meta["reference_sha256"] != file_hash(reference) or meta["model_hash"] != runner.meta["model_hash"] or meta["contract_hash"] != runner.meta["contract_hash"]:
        raise ValueError("Pack does not belong to this model/contract")
    for _ in range(warmup):
        runner(pack["image"][:1], pack["motions"][:1] if action_conditioned(runner.spec) else None)
    predictions = [[] for _ in runner.output_names]
    times = []
    for repeat in range(repeats):
        for index, x in enumerate(pack["image"]):
            start = time.perf_counter()
            outputs = runner(x[None], pack["motions"][index:index+1] if action_conditioned(runner.spec) else None)
            times.append((time.perf_counter() - start) * 1000)
            if repeat == 0:
                for collected, values in zip(predictions, outputs):
                    collected.append(values)
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    extra = {"motions": pack["motions"]} if action_conditioned(runner.spec) else {}
    np.savez_compressed(output, **extra, image=pack["image"], ids=pack["ids"], **{name: np.concatenate(predictions[i]) for i, name in enumerate(runner.output_names)})
    meta = {k: meta[k] for k in ("model_hash", "contract_hash", "reference_sha256")}
    meta.update({"backend": "TensorRT FP16 enabled", "candidate_sha256": file_hash(output), "engine_sha256": runner.meta["engine_sha256"], "latency_ms": percentiles(times), "measurement_scope": "H2D + inference + D2H; excludes camera/preprocess/control/motor", "environment": probe()})
    write_json(Path(output).with_suffix(".json"), meta)
    return meta


def percentiles(values):
    return {"count": len(values), "mean": float(np.mean(values)), "p50": float(np.percentile(values, 50)), "p95": float(np.percentile(values, 95)), "p99": float(np.percentile(values, 99)), "max": float(np.max(values))}
