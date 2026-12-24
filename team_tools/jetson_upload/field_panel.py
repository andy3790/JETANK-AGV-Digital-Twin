"""One-button driving and a separate operator-triggered measurement notebook (Jetson Python 3.6)."""
import ctypes
from ctypes.util import find_library
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
import weakref

import numpy as np
from auto_track import AutoTrack, MeasureControl, PULSES
from jetank_setup import _build_core
from road_lab import RoadPanel, MEAN, STD


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class MaskRunner:
    def __init__(self, engine):
        import tensorrt as trt
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(engine.read_bytes())
        if self.engine is None:
            raise ValueError("트랙 엔진을 열 수 없습니다.")
        self.context = self.engine.create_execution_context()
        cuda = ctypes.CDLL(find_library("cudart") or "libcudart.so")
        cuda.cudaMallocManaged.argtypes = (ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_uint)
        self.arrays, self.pointers = {}, []
        shapes = {"image": (1, 3, 224, 224), "route_logits": (1, 3, 56, 56)}
        if self.engine.num_bindings == 3:
            shapes["steering"] = (1, 1)
        if self.engine.num_bindings != len(shapes):
            raise ValueError("트랙 엔진 입출력 수 오류")
        for i in range(len(shapes)):
            name = self.engine.get_binding_name(i)
            shape = tuple(self.engine.get_binding_shape(i))
            if (shape != shapes.get(name) or self.engine.get_binding_dtype(i) != trt.float32
                    or self.engine.binding_is_input(i) != (name == "image")):
                raise ValueError("트랙 엔진 입출력 오류")
            size = int(np.prod(shape)) * 4
            ptr = ctypes.c_void_p()
            if cuda.cudaMallocManaged(ctypes.byref(ptr), size, 1):
                raise RuntimeError("CUDA 버퍼 할당 실패")
            block = (ctypes.c_ubyte * size).from_address(ptr.value)
            weakref.finalize(block, cuda.cudaFree, ptr)
            self.arrays[name] = np.frombuffer(block, np.float32).reshape(shape)
            self.pointers.append(ptr.value)

    def raw(self, bgr):
        normalized = (bgr[:, :, ::-1].astype(np.float32) / 255. - MEAN) / STD
        np.copyto(self.arrays["image"][0], normalized.transpose(2, 0, 1))
        if not self.context.execute_v2(bindings=self.pointers):
            raise RuntimeError("트랙 추론 실패")
        self.turn = float(self.arrays["steering"][0,0]) if "steering" in self.arrays else None
        result = self.arrays["route_logits"][0]
        if not np.isfinite(result).all():
            raise ValueError("트랙 마스크 출력 오류")
        return result

    def predict(self, bgr):
        logits = self.raw(bgr)
        prob = np.exp(logits - logits.max(axis=0))
        self.mask = prob / prob.sum(axis=0)
        probs = self.mask[1:].max(axis=0)
        rows = np.array([200.5, 140.5, 80.5], np.float32)
        slices = probs[(rows / 4).astype(int)]
        xs = 4 * slices.argmax(axis=1) + 2.
        scores = slices.max(axis=1).clip(.00001, .99999)
        road = float(np.clip(probs.max(), .00001, .99999))
        self.visibility_logits = np.log(scores / (1 - scores)), float(np.log(road / (1 - road)))
        return np.column_stack((xs, rows)), scores, road


def prepare_candidate(folder):
    import fcntl
    info = json.loads((folder / "auto_candidate.json").read_text(encoding="utf-8"))
    for name in ("auto_track.onnx", "field_profile.json", "mask_reference.npz"):
        if digest(folder / name) != info["sha256"][name]:
            raise ValueError("측정 프로필 또는 모델 해시 불일치")
    profile = json.loads((folder / "field_profile.json").read_text(encoding="utf-8"))
    checks = profile.get("heldout", {})
    if info.get("control_space") == "image":
        if profile.get("source") != "registered_static_photos_and_field_logs" or not profile.get("timing_pairs"):
            raise ValueError("영상·지연 프로필 출처 오류")
        profile["control_space"] = "image"
        steering = info.get("image_steering", {})
        pigment = steering.get("pigment_model")
        if pigment is not None:
            values = list(pigment["weights"]) + [pigment["cutoff"],pigment["bias"]]
            if len(values)!=5 or not np.isfinite(values).all():
                raise ValueError("잉크 색 기준값 오류")
            profile["pigment_model"] = pigment
        for key, ceiling in (("optical_mix", .35), ("inner_fraction", .45)):
            if key in steering:
                value = float(steering[key])
                if not 0 <= value <= ceiling:
                    raise ValueError("영상 조향 설정 범위 오류")
                profile[key] = value
        for name, expected in json.loads((folder / "road_field_fp32.reference.json").read_text(encoding="utf-8"))["file_sha256"].items():
            if digest(folder / name) != expected:
                raise ValueError("자동 주행 배포 파일 불일치 " + name)
    elif (profile.get("status") != "heldout_pass" or profile.get("source") != "physical_recordings"
            or not all(checks.get(name) is True for name in ("optics", "straight", "sharp_left", "sharp_right", "coast"))):
        raise ValueError("실차 보정 검증 결과를 확인하세요.")
    threshold = float(info["track_probability"])
    if not .0 < threshold < 1.:
        raise ValueError("검증된 인식 기준값이 필요합니다.")
    profile["track_probability"] = threshold
    engine = folder / "auto_track.engine"

    def check(path):
        runner = MaskRunner(path)
        with np.load(str(folder / "mask_reference.npz")) as data:
            for i, (bgr, expected) in enumerate(zip(data["bgr"], data["logits"])):
                np.testing.assert_allclose(runner.raw(bgr), expected, rtol=.004, atol=.035)
                if profile.get("control_space") == "image":
                    np.testing.assert_allclose(runner.turn, data["steering"][i], rtol=.004, atol=.005)
    with (folder / "auto_track.onnx").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if engine.is_file():
            try:
                check(engine)
                return engine, profile
            except (RuntimeError, ValueError, AssertionError):
                pass
        with tempfile.TemporaryDirectory(dir=str(folder)) as tmp:
            pending = Path(tmp) / engine.name
            _build_core(folder / "auto_track.onnx", pending)
            check(pending)
            os.replace(str(pending), str(engine))
    return engine, profile


class FieldPanel(RoadPanel):
    def __init__(self, engine, mode, candidate=None):
        import ipywidgets as widgets
        if mode not in ("measure", "auto") or (mode == "auto" and candidate is None):
            raise ValueError("현장 실행 모드 오류")
        super().__init__(engine, trial_pwm=.39)
        self.mode, self.candidate = mode, candidate
        self.controller.options = [(mode, mode)]
        self.controller.value = mode
        self.manual = MeasureControl()
        self.log_toggle.value = self.clip_toggle.value = True
        self.drive_button.description = "보정 기록 시작" if mode == "measure" else "자동 주행"
        view = [widgets.HBox([self.drive_button, self.stop_button])]
        if mode == "measure":
            onset = widgets.FloatSlider(description="기동 PWM", min=.05, max=.39, step=.02, value=.15)
            view.append(onset)
            buttons = []
            for title, name in (("기동", "onset"), ("직진", "straight"), ("완만 좌", "left"), ("완만 우", "right"),
                               ("급좌", "sharp_left"), ("급우", "sharp_right")):
                button = widgets.Button(description=title)

                def pulse(_, key=name):
                    if self.cancel is None or self.cancel.is_set() or self.child is None or self.echo.value < self.started:
                        return
                    left, right, seconds = PULSES[key] if key in PULSES else (onset.value, onset.value, .65)
                    if self.manual.pulse(key, (left, right), seconds, time.monotonic()):
                        self._mark("pulse_" + key)
                button.on_click(pulse)
                buttons.append(button)
            view.extend((widgets.HBox(buttons[:3]), widgets.HBox(buttons[3:])))
        self.status.value = "보정 기록 시작 후 버튼마다 짧게 움직입니다." if mode == "measure" else "자동 주행 대기"
        self.view.children = tuple(view + [self.status, self.image, self.log_info, self.ping, self.echo])

    def _context(self):
        return {"recording_purpose": self.mode}

    def _runner(self):
        return MaskRunner(self.candidate[0]) if self.mode == "auto" else super()._runner()

    def _controller(self):
        if self.mode == "auto":
            return AutoTrack(self.candidate[1])
        self.manual.stop("startup")
        return self.manual
