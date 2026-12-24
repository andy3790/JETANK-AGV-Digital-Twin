"""Set up the selected FP32 engine and field controller on the target Jetson."""
from contextlib import contextmanager, ExitStack
import errno
import hashlib
import json
import os
from pathlib import Path
import socket
import tempfile


def reference(folder):
    return json.loads((folder / "road_field_fp32.reference.json").read_text(encoding="utf-8"))


def _build_core(model, destination):
    import tensorrt as trt
    logger = trt.Logger(trt.Logger.WARNING)
    flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    with trt.Builder(logger) as builder, builder.create_network(flags) as network, builder.create_builder_config() as config:
        config.max_workspace_size = 128 * 1024 * 1024
        with trt.OnnxParser(network, logger) as parser:
            if not parser.parse(model.read_bytes()):
                raise RuntimeError("\n".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
            engine = builder.build_engine(network, config)
            if engine is None:
                raise RuntimeError("JETANK에서 FP32 엔진을 만들 수 없습니다.")
            with engine, engine.serialize() as data:
                destination.write_bytes(bytes(data))


def prepare_engine(folder):
    import fcntl
    from road_lab import check_engine
    spec = reference(folder)
    net = folder / "road_core.onnx"
    engine = folder / spec["engine_name"]
    with net.open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for name, expected in spec["file_sha256"].items():
            if hashlib.sha256((folder / name).read_bytes()).hexdigest() != expected:
                raise ValueError("배포 파일의 해시가 일치하지 않습니다: " + name)
        if engine.is_file():
            try:
                check_engine(engine, folder)
                return engine
            except (ValueError, RuntimeError, AssertionError):
                print("기존 엔진 기준 검사 실패. 이 장치에서 새로 만듭니다.")
        print("이 JETANK에서 최초 FP32 엔진을 생성합니다.", flush=True)
        with tempfile.TemporaryDirectory(prefix=".jetank-build-", dir=str(folder)) as tmp:
            pending = Path(tmp) / engine.name
            _build_core(net, pending)
            check_engine(pending, folder)
            os.replace(str(pending), str(engine))
    return engine


def find_calibration(folder, selected=None):
    if selected is not None:
        return (folder / Path(selected).expanduser()).resolve()
    local = folder / "centered_calibration.json"
    sibling = folder.parent / "Road_Head_Lab" / local.name
    return sibling if not local.is_file() and sibling.is_file() else local


def make_controller(mode, folder, profile_path, spec, direction="forward"):
    from road_control import FieldController, measured_profile
    if mode == "junction":
        from junction_policy import make_junction
        return make_junction(folder, direction)
    if mode == "smooth":
        return FieldController(mode)
    if mode != "taught":
        raise ValueError("알 수 없는 조향 모드")
    if not profile_path.is_file():
        raise ValueError("최초 매트 조향에는 장비 실측 centered_calibration.json이 필요합니다.")
    profile = measured_profile(profile_path, spec)
    settings = spec["settings"]
    calibration = dict(camera=profile["camera"], drive=profile["drive"], teaching_map=str(folder / "original_mat.npz"),
                       edge_band=settings["edge_band"], entry_margin=settings["entry_margin_m"],
                       edge_lead_s=settings["edge_lead_s"], corner_timing=settings["corner_timing"])
    return FieldController(mode, calibration, settings["lookahead_m"], settings["curve_scale"])


def drive_step(control, frame, points, scores, road, speed, now, captured):
    from road_control import MAX_AGE, hold_reason
    if control.mode in ("auto", "measure"):
        return control.step(frame, speed, now, captured)
    if control.mode == "junction":
        from junction_policy import junction_step
        return junction_step(control, frame, points, scores, road, speed, now, captured)
    if control.mode != "taught":
        return control.step(points, scores, road, speed, now, captured)
    rgb = frame[:, :, ::-1]
    navigator = control.policy.navigator
    # The first atlas search can outlast a motor lease. Locate while parked, then
    # reacquire on fresh frames before the controller is allowed to request PWM.
    if navigator.pose is None and 0 <= now - captured < MAX_AGE and hold_reason(points, scores, road, speed) is None:
        control.stop("map_acquire")
        navigator.locate(rgb)
        return None, "최초 매트 위치 대조 · 새 영상 대기"
    return control.step(points, scores, road, speed, now, captured, rgb=rgb)


@contextmanager
def motor_lock(engine):
    """Exclude all upload folders, and interoperate with the previous Road_Head_Lab."""
    import fcntl
    folder = Path(engine).resolve().parent
    with ExitStack() as stack:
        shared = stack.enter_context(socket.socket(socket.AF_UNIX, socket.SOCK_STREAM))
        try:
            shared.bind("\0jetank-road-motors-v1")
            for path in set((folder / "road_fp32.engine", folder.parent / "Road_Head_Lab" / "road_fp32.engine")):
                if path.is_file():
                    handle = stack.enter_context(path.open("rb"))
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno in (errno.EADDRINUSE, errno.EWOULDBLOCK, errno.EAGAIN):
                raise RuntimeError("다른 주행 세션이 모터를 사용 중입니다.") from exc
            raise
        yield
