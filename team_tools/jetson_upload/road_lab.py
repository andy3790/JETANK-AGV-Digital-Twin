"""Live JETANK road-head test with opt-in telemetry and an in-memory camera preview."""
import atexit
import ctypes
from ctypes.util import find_library
import json
import math
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import threading
import time
import uuid
import weakref

import numpy as np

from edge_runtime import CORE_SHAPES, EdgeDecoder, edge_crops
from jetank_setup import drive_step, find_calibration, make_controller, motor_lock, reference
from road_clips import WINDOW_S
from road_log import DriveLog, motor_reporter
from road_control import (CONTRACT, DEFAULT_SPEED, LEASE, MAX_AGE, MAX_OUTER_BOOST, MAX_PWM,
                          POLICY_ARCHIVE, ROAD_VISIBLE, SIM_DRIVE, SIM_SPEED_LIMIT, VISIBLE,
                          RoadPolicy, FieldController, track_command)


MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
BROWSER_TIMEOUT = 3.0
MOTOR_START_TIMEOUT = 25.0


class RoadEngine:
    """The release's image-only FP32 graph, using the Jetson CUDA runtime."""
    def __init__(self, path, assets=None):
        import tensorrt as trt
        self.decoder = EdgeDecoder((assets or Path(path).parent) / "edge_geometry.npz")
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(Path(path).read_bytes())
        if self.engine is None:
            raise RuntimeError("이 장치에서 TensorRT 엔진을 열 수 없습니다.")
        self.context = self.engine.create_execution_context()
        self.cuda = ctypes.CDLL(find_library("cudart") or "libcudart.so")
        self.cuda.cudaMallocManaged.argtypes = (ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_uint)
        self.cuda.cudaFree.argtypes = (ctypes.c_void_p,)
        self.cuda.cudaGetErrorString.argtypes = (ctypes.c_int,)
        self.cuda.cudaGetErrorString.restype = ctypes.c_char_p
        self.buffers, self.bindings = {}, []
        for index in range(self.engine.num_bindings):
            name = self.engine.get_binding_name(index)
            shape = tuple(self.engine.get_binding_shape(index))
            if (CORE_SHAPES.get(name) != shape or self.engine.binding_is_input(index) != (name in ("image", "edge_crops"))
                    or self.engine.get_binding_dtype(index) != trt.float32):
                raise ValueError("예상과 다른 엔진 입출력: " + name)
            size = int(np.prod(shape)) * 4
            ptr = ctypes.c_void_p()
            status = self.cuda.cudaMallocManaged(ctypes.byref(ptr), size, 1)
            if status:
                raise RuntimeError(self.cuda.cudaGetErrorString(status).decode("utf-8", "replace"))
            storage = (ctypes.c_ubyte * size).from_address(ptr.value)
            weakref.finalize(storage, self.cuda.cudaFree, ptr)
            self.buffers[name] = np.frombuffer(storage, np.float32).reshape(shape)
            self.bindings.append(ptr.value)
        if set(self.buffers) != set(CORE_SHAPES):
            raise ValueError("도로 엔진 입출력 누락")

    def raw(self, tensor):
        if tensor.shape != CORE_SHAPES["image"] or tensor.dtype != np.float32:
            raise ValueError("Expected float32 image [1,3,224,224]")
        np.copyto(self.buffers["image"], tensor)
        crops = edge_crops(tensor)
        np.copyto(self.buffers["edge_crops"], crops)
        if not self.context.execute_v2(bindings=self.bindings):
            raise RuntimeError("TensorRT 실행 실패")
        return self.decoder.decode(tensor, crops, self.buffers["global_logits"], self.buffers["edge_logits"])

    def predict(self, bgr):
        if bgr.shape != (224, 224, 3) or bgr.dtype != np.uint8:
            raise ValueError("Expected uint8 BGR camera frame [224,224,3]")
        rgb = bgr[:, :, ::-1].astype(np.float32) / np.float32(255)
        image = np.ascontiguousarray(((rgb - MEAN) / STD).transpose(2, 0, 1)[None])
        points, point_logits, road_logit = self.raw(image)
        if not all(np.isfinite(value).all() for value in (points, point_logits, road_logit)):
            raise ValueError("유효하지 않은 모델 출력")
        self.visibility_logits = (point_logits[0], float(road_logit[0, 0]))
        return points[0], sigmoid(point_logits[0]), float(sigmoid(road_logit[0, 0]))


def sigmoid(value):
    return 1.0 / (1.0 + np.exp(-np.clip(value, -60, 60)))


def check_engine(path, assets=None):
    """One generated RGB gradient and its original CPU ONNX outputs; no dataset needed."""
    y, x = np.indices((224, 224))
    rgb = np.stack((x, y, (x + y) % 256), axis=-1).astype(np.uint8)
    image = ((rgb.astype(np.float32) / np.float32(255) - MEAN) / STD).transpose(2, 0, 1)[None]
    folder = assets or Path(path).parent
    spec = reference(folder)
    if spec["pattern"] != "rgb_xy_gradient_v1" or spec["engine_name"] != Path(path).name:
        raise ValueError("엔진에 대응하는 RGB 기준값을 확인하세요.")
    expected = [spec["outputs"][key] for key in ("waypoints_px", "waypoint_visible_logits", "road_visible_logit")]
    actual = RoadEngine(path, folder).raw(image)
    for value, target, tol in zip(actual, expected, (0.005, 0.05, 0.05)):
        np.testing.assert_allclose(value, target, rtol=0, atol=tol)


def initialize_pose():
    """Manufacturer arm home and downward camera tilt for this installation."""
    try:
        from SCSCtrl import TTLServo
    except ModuleNotFoundError as exc:
        if exc.name != "SCSCtrl" or not Path("/workspace/JETANK/SCSCtrl").is_dir():
            raise
        sys.path.insert(0, "/workspace/JETANK")
        from SCSCtrl import TTLServo
    settings = ((1, 0, 150), (2, 0, 150), (3, 0, 150), (4, 0, 150), (5, 50, 100))
    targets = {}
    for servo, angle, speed in settings:
        targets[servo] = TTLServo.servoAngleCtrl(servo, angle, -1 if servo == 5 else 1, speed)
        time.sleep(0.1)
    deadline = time.monotonic() + 4
    while time.monotonic() < deadline:
        missing = []
        for servo, goal in targets.items():
            value, comm, error = TTLServo.packetHandler.read2ByteTxRx(
                TTLServo.portHandler, servo, TTLServo.ADDR_SCS_PRESENT_POSITION)
            if comm != TTLServo.COMM_SUCCESS or error or abs(value - goal) > 12:
                missing.append(servo)
        if not missing:
            return
        time.sleep(0.1)
    raise RuntimeError("초기 자세 도달을 확인하지 못한 서보: {}".format(missing))


class Camera:
    def __init__(self):
        import gi
        gi.require_version("Gst", "1.0")
        gi.require_version("GstVideo", "1.0")
        from gi.repository import Gst, GstVideo
        self.gst, self.video = Gst, GstVideo
        Gst.init(None)
        self.pipe = Gst.parse_launch(
            "nvarguscamerasrc ! video/x-raw(memory:NVMM),width=816,height=616,format=NV12,framerate=21/1 ! "
            "nvvidconv ! video/x-raw,width=224,height=224,format=BGRx ! videoconvert ! "
            "video/x-raw,format=BGR ! appsink name=frames drop=true max-buffers=1 sync=false")
        self.sink = self.pipe.get_by_name("frames")
        if self.pipe.set_state(Gst.State.PLAYING) == Gst.StateChangeReturn.FAILURE:
            self.close()
            raise RuntimeError("카메라를 열 수 없습니다.")

    def read(self):
        gst = self.gst
        sample = self.sink.emit("try-pull-sample", 2 * gst.SECOND)
        if sample is None:
            raise RuntimeError("카메라 응답 시간 초과")
        buf = sample.get_buffer()
        if buf.pts == gst.CLOCK_TIME_NONE:
            raise RuntimeError("프레임 시각 누락")
        info = self.video.VideoInfo()
        if not info.from_caps(sample.get_caps()) or (info.width, info.height) != (224, 224):
            raise RuntimeError("카메라 규격 불일치")
        ok, view = buf.map(gst.MapFlags.READ)
        if not ok:
            raise RuntimeError("카메라 프레임 읽기 실패")
        try:
            rows = np.frombuffer(view.data, np.uint8).reshape(224, info.stride[0])
            bgr = rows[:, :224 * 3].reshape(224, 224, 3).copy()
        finally:
            buf.unmap(view)
        pts = int(buf.pts)
        age = (self.pipe.get_clock().get_time() - self.pipe.get_base_time() - pts) / gst.SECOND
        if age < -0.005:
            raise RuntimeError("카메라와 시스템 시각 불일치")
        return bgr, time.monotonic() - max(age, 0.0), pts

    def close(self):
        self.pipe.set_state(self.gst.State.NULL)


def preview_jpeg(bgr, points, scores, road):
    import cv2
    frame = bgr.copy()
    prev = None
    for index, ((x, y), v) in enumerate(zip(points, scores), 1):
        if road < ROAD_VISIBLE or v < VISIBLE or not (0 <= x < 224 and 0 <= y < 224):
            prev = None
            continue
        point = (min(223, int(round(x))), min(223, int(round(y))))
        if prev is not None:
            cv2.line(frame, prev, point, (25, 235, 220), 2)
        cv2.circle(frame, point, 3, (25, 235, 220), -1)
        cv2.putText(frame, str(index), (min(213, point[0] + 4), max(12, point[1] - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (25, 235, 220), 1, cv2.LINE_AA)
        prev = point
    ok, encoded = cv2.imencode(".jpg", frame)
    if not ok:
        raise RuntimeError("미리보기 인코딩 실패")
    return encoded.tobytes()


def motor_worker(stream, engine_path, robot_factory=None, status=None, report=None, reverse_limit=None):
    """A fresh command powers the tracks only until its lease expires."""
    with motor_lock(engine_path):
        if robot_factory is None:
            from jetbot import Robot
            robot_factory = Robot
        robot = robot_factory()
        frame, capture, expires = None, None, None
        try:
            robot.stop()
            print("READY", file=status, flush=True)
            if report:
                report("stop_returned", "startup", None, None, 0., 0., None)
            poller = select.poll()
            poller.register(stream, select.POLLIN)
            while True:
                timeout_ms = None
                if expires is not None:
                    remaining = expires - time.monotonic()
                    if remaining <= 0:
                        robot.stop()
                        if report and frame is not None:
                            report("stop_returned", "lease_expired", frame, capture, 0., 0., expires)
                        expires = None
                        continue
                    timeout_ms = int(math.ceil(remaining * 1000))
                events = poller.poll(timeout_ms)
                if not events:
                    continue
                # A closed control pipe takes priority over queued forward commands.
                if events[0][1] & (select.POLLHUP | select.POLLERR | select.POLLNVAL):
                    break
                line = stream.readline()
                if not line:
                    break
                fields = line.split()
                frame = int(fields.pop()) if len(fields) == 4 else None
                capture, left, right = map(float, fields)
                now = time.monotonic()
                # Only the road package supplies a signed inner-track envelope.
                floor = -reverse_limit(max(left, right)) if reverse_limit is not None else 0.
                if not math.isfinite(capture) or not all(floor <= v <= MAX_PWM for v in (left, right)):
                    raise ValueError("모터 명령 범위 오류")
                if (left == right == 0) or not 0 <= now - capture < MAX_AGE:
                    action = "already_stopped"
                    if expires is not None:
                        robot.stop()
                        action = "stop_returned"
                        expires = None
                    if report and frame is not None:
                        reason = "zero_command" if left == right == 0 else "stale_capture"
                        report(action, reason, frame, capture, 0., 0., None)
                    continue
                expires = min(capture + MAX_AGE, now + LEASE)
                robot.set_motors(left, right)
                if report and frame is not None:
                    report("set_motors_returned", "fresh_command", frame, capture, left, right, expires)
        finally:
            robot.stop()
            if report:
                report("stop_returned", "worker_exit", frame, capture, 0., 0., expires)


class RoadPanel:
    def __init__(self, engine, trial_pwm=None, calibration_file=None):
        import ipywidgets as widgets
        from IPython import get_ipython
        from tornado.ioloop import PeriodicCallback
        self.engine = Path(engine).resolve()
        self.model_reference = reference(self.engine.parent)
        self.calibration_path = find_calibration(self.engine.parent, calibration_file)
        self.loop = get_ipython().kernel.io_loop
        self.image = widgets.Image(format="jpeg", width=336, height=336)
        self.status = widgets.Label(value="정지 · 미리보기 또는 출발을 누르세요.")
        self.preview_button = widgets.Button(description="10초 미리보기")
        self.drive_button = widgets.Button(description="출발", button_style="success")
        self.stop_button = widgets.Button(description="정지", button_style="danger")
        self.log_toggle = widgets.Checkbox(value=False, description="주행 로그 저장")
        self.clip_toggle = widgets.Checkbox(value=False, description="이벤트 원본 영상")
        junction = bool(self.model_reference.get("junction"))
        modes = [("최초 매트 · 실측 보정", "taught"), ("기존 목표점 조향", "smooth")]
        if junction:
            modes.insert(0, ("노란 S자 · 외곽선 유지", "junction"))
        self.controller = widgets.Dropdown(description="조향", options=modes,
            value="taught" if self.calibration_path.is_file() else "junction" if junction else "taught")
        if not junction and not self.calibration_path.is_file():
            self.status.value = "실측 보정 파일을 준비하거나 기존 목표점 조향을 선택하세요."
        self.floor = widgets.Dropdown(description="바닥", options=[("최초 매트", "original_mat"), ("짙은 보라", "dark_purple")])
        self.light = widgets.Dropdown(description="조명", options=[("일반", "normal"), ("밝은 직하", "bright_direct")])
        self.split = widgets.Dropdown(description="데이터 용도", options=[("학습", "train"), ("검증", "val"), ("시험", "test")])
        self.direction = widgets.Dropdown(description="방향", options=[("정방향 · 노랑→주황","forward"),("역방향 · 노랑→빨강","reverse")])
        self.start_pose = widgets.Text(description="시작 위치", value="start_A")
        self.section = widgets.Text(description="통과 구간", value="")
        self.start_visible = widgets.Checkbox(value=False, description="출발 시 길 보임 확인")
        self.mark_buttons = []
        for label, name in (("정상 통과", "normal_pass"), ("랩 시작", "lap_start"),
                            ("랩 완주", "lap_complete"), ("사람 개입", "intervention")):
            button = widgets.Button(description=label)
            button.on_click(lambda _, event=name: self._mark(event))
            self.mark_buttons.append(button)
        self.stop_time = None
        self.log_info = widgets.Label()
        self._log_lock = threading.Lock()
        self._log_run = self._log = self._last_log = self._motor_reader = None
        self.speed = widgets.FloatSlider(
            description="속도 (PWM)", value=(.39 if junction else DEFAULT_SPEED) if trial_pwm is None else trial_pwm,
            disabled=trial_pwm is not None, min=0.0, max=MAX_PWM,
            step=0.01, readout_format=".2f", continuous_update=True)
        # JetBot's heartbeat uses a browser-side widget link to echo kernel pings.
        hidden = widgets.Layout(display="none")
        self.ping = widgets.FloatText(layout=hidden)
        self.echo = widgets.FloatText(layout=hidden)
        self.link = widgets.jsdlink((self.ping, "value"), (self.echo, "value"))
        self.pulse = PeriodicCallback(self._ping_browser, 500)
        self.view = widgets.VBox([widgets.HBox([self.preview_button, self.drive_button, self.stop_button]),
                                 widgets.HBox([self.controller, self.speed]), widgets.HBox([self.floor, self.light]),
                                 widgets.HBox([self.start_pose, self.direction, self.start_visible]), self.section,
                                 widgets.HBox([self.log_toggle, self.clip_toggle, self.split]), widgets.HBox(self.mark_buttons),
                                 self.log_info, self.status,
                                 self.image, self.ping, self.echo])
        self.lock = threading.Lock()
        self.thread = None
        self.child = None
        self.cancel = None
        self.closed = False
        self.preview_button.on_click(lambda _: self.start(False))
        self.drive_button.on_click(lambda _: self.start(True))
        self.stop_button.on_click(lambda _: self.stop())
        self.log_toggle.observe(self._sync_log, names="value")
        atexit.register(self.stop)

    def _context(self):
        return dict(floor=self.floor.value, lighting=self.light.value, section=self.section.value.strip())

    def _mark(self, event):
        log = self._log
        if log is not None:
            log.mark(event, self._context())

    def _log_notice(self, log, message):
        def show():
            if not self.closed and self._last_log is log:
                self.log_info.value = "{} · logs/{}".format(message, log.path.name)
                if log.unavailable and self._log is log:
                    self.log_toggle.value = False
        self.loop.add_callback(show)

    def _sync_log(self, change=None):
        with self._log_lock:
            if self._log_run is None:
                return
            if self.log_toggle.value and self._log is None:
                mode, run_id = self._log_run
                header = dict(mode=mode, run_id=run_id, run_start_mono_s=self.started,
                              python=sys.version.split()[0], numpy=np.__version__, image_bgr_shape=[224, 224, 3],
                              image_sample_stride=8, gray_rgb_weights=[0.299, 0.587, 0.114],
                              point_order=["near", "middle", "far"], contract=CONTRACT, sim_drive=SIM_DRIVE,
                              sim_speed_limit=SIM_SPEED_LIMIT, max_pwm=MAX_PWM, outer_boost=MAX_OUTER_BOOST,
                              segment_start_slider_pwm=self.speed.value, max_age_s=MAX_AGE, lease_s=LEASE,
                              browser_timeout_s=BROWSER_TIMEOUT, controller=self.controller.value,
                              controller_settings=FieldController.settings, capture_clips=self.clip_toggle.value,
                              start_pose=self.start_pose.value.strip(), direction=self.direction.value, start_visible=self.start_visible.value, session_split=self.split.value,
                              model_file=self.engine.name, environment=self._context(),
                              model_checkpoint_sha256=self.model_reference.get("checkpoint_sha256"),
                              model_onnx_sha256=self.model_reference.get("onnx_sha256"))
                source = Path(__file__).resolve()
                field_mode = self.controller.value in ("auto", "measure")
                if field_mode:
                    for key in ("direction", "start_pose", "start_visible"):
                        header.pop(key)
                    header.update(session_split="unassigned", capture_clips=True,
                                  controller_settings={}, field_build=self.model_reference.get("field_auto"))
                    if self.controller.value == "auto":
                        header["control_space"] = self.candidate[1].get("control_space", "measured")
                files = (self.engine, POLICY_ARCHIVE, source, source.with_name("road_log.py"),
                         source.with_name("road_control.py"), source.with_name("road_clips.py"))
                if self.controller.value == "junction":
                    header["junction"] = self.model_reference["junction"]
                    header["controller_settings"] = dict(FieldController.settings, sharp_curve_scale=1., near_only_scale=1.)
                    files += tuple(source.with_name(n) for n in ("jetank_setup.py", "junction_control.py",
                                   "junction_stripe.py", "junction_policy.py", "junction_servo.npz"))
                if self.controller.value == "taught" and mode == "drive":
                    files += (self.calibration_path, self.engine.parent / "original_mat.npz")
                    header["taught_settings"] = self.model_reference["settings"]
                if self.model_reference:
                    files += (source.with_name("road_field_fp32.reference.json") if field_mode else self.engine.with_suffix(".reference.json"),)
                if self.controller.value == "auto":
                    header["model_onnx_sha256"] = self.model_reference["field_auto"]["candidate_sha256"]
                    header.pop("model_checkpoint_sha256", None)
                    files += tuple(source.with_name(n) for n in
                                   ("auto_track.py", "auto_candidate.json", "auto_track.onnx", "field_profile.json"))
                self._log = self._last_log = DriveLog(self.engine.parent / "logs", header, files, self._log_notice)
                if field_mode:
                    self._log.clips.capture_all = True
                self.clip_toggle.disabled = True
                self._log.thread.start()
            elif not self.log_toggle.value and self._log is not None:
                self.clip_toggle.disabled = False
                self._log.finish("logging_off")
                self._log = None

    def _finish_log(self, reason, count, stage):
        with self._log_lock:
            self._log_run = None
            if self._log is not None:
                self._log.finish(reason, run_frames=count, last_stage=stage)
                self._log = None

    def _read_motor_events(self, fd, token):
        with os.fdopen(fd, "rb") as stream:
            for line in stream:
                log = self._log
                if log is None or log.finished.is_set() or self.cancel is not token:
                    continue
                try:
                    event = json.loads(line.decode("utf-8"))
                except ValueError:
                    event = dict(kind="motor_error", mono_s=time.monotonic(),
                                 message=line.decode("utf-8", "replace").strip())
                log.add(event)

    def _ping_browser(self):
        self.ping.value = time.monotonic()

    def start(self, drive):
        if self.closed or (self.thread and self.thread.is_alive()):
            return
        if drive and self.controller.value == "junction" and (self.floor.value != "original_mat" or not self.start_visible.value):
            self.status.value = "노란 S자 조향은 최초 매트에서 출발 시 길 보임을 확인하고 시작하세요."
            return
        if drive and self.controller.value == "taught" and not self.calibration_path.is_file():
            self.status.value = "최초 매트 조향에는 실측 보정 파일이 필요합니다: {}".format(self.calibration_path)
            return
        token = threading.Event()
        self.cancel = token
        self.stop_time = None
        self.split.disabled = self.controller.disabled = self.direction.disabled = self.start_pose.disabled = self.start_visible.disabled = True
        self.started = time.monotonic()
        self._log_run = ("drive" if drive else "preview", uuid.uuid4().hex)
        self._sync_log()
        if drive:
            self._ping_browser()
            self.pulse.start()
        self.preview_button.disabled = self.drive_button.disabled = True
        self.status.value = "카메라 준비 중"
        self.thread = threading.Thread(target=self._run, args=(drive, token), daemon=True)
        self.thread.start()

    def stop(self):
        stopped_at = time.monotonic()
        with self.lock:
            first_stop = self.cancel is not None and not self.cancel.is_set()
            if self.cancel:
                if first_stop:
                    self.stop_time = stopped_at
                self.cancel.set()
            if self.child and self.child.stdin and not self.child.stdin.closed:
                self.child.stdin.close()
        log = self._log
        if first_stop and log:
            log.mark("panel_close" if self.closed else "user_stop", self._context(), stopped_at)
        if not self.closed and self.thread and self.thread.is_alive():
            self.status.value = "모터 정지 · 영상 저장 중"

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.stop()
        atexit.unregister(self.stop)
        self.pulse.stop()
        if self.thread:
            self.thread.join(timeout=5)
        if self._last_log and self._last_log.finished.is_set():
            self._last_log.thread.join(timeout=2)
        self.image.value = b""
        self.link.unlink()
        self.ping.close()
        self.echo.close()
        self.log_toggle.close()
        self.log_info.close()
        self.view.close()

    def _ui(self, token, message, jpeg=None, done=False):
        if self.closed or self.cancel is not token:
            return
        if token.is_set() and not done:
            return
        self.status.value = message
        if jpeg is not None:
            self.image.value = jpeg
        if done:
            self.pulse.stop()
            self.image.value = b""
            self.preview_button.disabled = self.drive_button.disabled = False
            self.split.disabled = self.controller.disabled = self.direction.disabled = self.start_pose.disabled = self.start_visible.disabled = False
            self.clip_toggle.disabled = False

    def _start_motors(self, token):
        # A dedicated descriptor keeps native driver output out of the handshake.
        read_fd, write_fd = os.pipe()
        with os.fdopen(read_fd, "rb", buffering=0) as status:
            try:
                with self.lock:
                    if token.is_set():
                        return False
                    args = [sys.executable, "-B", "-u", str(Path(__file__).resolve()),
                            "--motor", str(self.engine), str(write_fd)]
                    self.child = subprocess.Popen(
                        args, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                        pass_fds=(write_fd,), bufsize=0, start_new_session=True)
                    os.set_blocking(self.child.stdin.fileno(), False)
            finally:
                os.close(write_fd)
            deadline = time.monotonic() + MOTOR_START_TIMEOUT
            while not token.is_set():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise RuntimeError("모터 초기화 응답 시간 초과")
                if select.select([status], [], [], min(0.1, remaining))[0]:
                    message = status.readline().decode("utf-8", "replace").strip()
                    if message == "READY":
                        # Keep the same status pipe open for nonblocking driver events.
                        self._motor_reader = threading.Thread(target=self._read_motor_events,
                                                              args=(os.dup(read_fd), token), daemon=True)
                        self._motor_reader.start()
                        return not token.is_set()
                    raise RuntimeError(message or "모터 프로세스가 준비 전에 종료됐습니다.")
            return False

    def _runner(self):
        return RoadEngine(self.engine)

    def _controller(self):
        return make_controller(self.controller.value, self.engine.parent, self.calibration_path,
                               self.model_reference, self.direction.value)

    def _run(self, drive, token):
        cam, count, reason = None, 0, "미리보기 완료"
        stage = "engine_init"
        last_pts = -1
        try:
            runner = self._runner()
            # First inference may initialize CUDA kernels. Warm up before driving.
            stage = "warmup"
            runner.predict(np.zeros((224, 224, 3), np.uint8))
            if token.is_set():
                return
            stage = "camera_init"
            cam = Camera()
            control = None
            if drive or self.controller.value in ("junction", "auto", "measure"):
                stage = "controller_init"
                control = self._controller()
            stage = "motor_start" if drive else "preview"
            if drive and not self._start_motors(token):
                return
            preview_end = time.monotonic() + 10
            policy = control.policy if drive else None
            decision_frame = None
            last_ui = 0.0
            while not token.is_set() and (drive or time.monotonic() < preview_end):
                stage = "camera_read"
                frame, captured, pts = cam.read()
                if token.is_set():
                    break
                if pts <= last_pts:
                    raise RuntimeError("새 카메라 프레임을 받지 못했습니다.")
                previous_pts, last_pts = last_pts, pts
                stage = "predict"
                infer_start = time.monotonic()
                points, scores, road = runner.predict(frame)
                count += 1
                log = self._log
                now = time.monotonic()
                if control is not None and control.mode == "auto":
                    control.frame_mask = runner.mask
                    control.frame_turn = getattr(runner, "turn", None)
                recording = log is not None and not log.finished.is_set()
                speed = self.speed.value
                state = "preview"
                status, command, sent, echo = "preview", None, None, None
                before = policy.choice if drive else None
                disconnected = False
                if drive:
                    stage = "drive_control"
                    state = "hold"
                    echo = self.echo.value
                    disconnected = now - max(self.started, echo) > BROWSER_TIMEOUT
                    if disconnected:
                        control.stop("browser_timeout")
                        state = "browser_timeout"
                        reason = status = "조작 화면 연결 끊김"
                    elif echo < self.started:
                        control.stop("browser_unconfirmed")
                        command, status = None, "조작 화면 연결 확인 중"
                    else:
                        command, status = drive_step(control, frame, points, scores, road, speed, now, captured)
                        if command is not None and not 0 <= time.monotonic() - captured < MAX_AGE:
                            control.stop("stale_after_steering")
                            command, status = None, "조향 계산 중 영상 유효 시간 초과"
                        elif command is not None:
                            state = "moving_command"
                            if before is not policy.choice:
                                decision_frame = count
                    left, right = command if command is not None else (0.0, 0.0)
                    control_done = time.monotonic()
                    if not disconnected:
                        with self.lock:
                            if token.is_set():
                                break
                            if self.child.poll() is not None:
                                raise RuntimeError("모터 프로세스가 종료됐습니다 (코드 {}).".format(self.child.returncode))
                            tag = " {}".format(count) if recording else ""
                            data = "{:.9f} {:.6f} {:.6f}{}\n".format(captured, left, right, tag).encode("ascii")
                            os.write(self.child.stdin.fileno(), data)
                            if control.centered:
                                control.policy.record_applied((round(left,6),round(right,6)))
                            if recording:
                                sent = time.monotonic()
                if not drive and control is not None:
                    # The preview computes visual targets with a separate controller and no motor process.
                    drive_step(control, frame, points, scores, road, speed, now, captured)
                evidence = (getattr(control, "junction_stats", None)
                            if control and not disconnected and (not drive or echo >= self.started) else None)
                if recording:
                    decision = None
                    if command is not None:
                        decision = dict(policy.choice, source_frame=decision_frame, reused=before is policy.choice)
                        if "candidate_index" in decision:
                            decision["candidate_index"] = int(decision["candidate_index"])
                    point_logits, road_logit = runner.visibility_logits
                    row = dict(kind="frame", frame=count, mono_s=now, capture_mono_s=captured, camera_pts_ns=pts,
                               pts_delta_ms=(pts - previous_pts) / 1e6 if previous_pts >= 0 else None,
                               predict_start_mono_s=infer_start, predict_ms=(now - infer_start) * 1000.,
                               frame_age_ms=(now - captured) * 1000., browser_echo_mono_s=echo, slider_pwm=speed,
                               points_px=points.tolist(), point_logits=point_logits.tolist(), road_logit=road_logit,
                               point_prob=scores.tolist(), road_prob=road, point_pass=(scores >= VISIBLE).tolist(),
                               road_pass=bool(road >= ROAD_VISIBLE), camera_fresh=0 <= now - captured < MAX_AGE,
                               state=state, decision=decision, reason=status,
                               control_cause=control.cause if drive else None, control_mono_s=now if drive else None,
                               target_pwm=control.target if drive else None, curve_scale=control.scale if drive else None,
                               policy_pwm=command, command_sent_mono_s=sent,
                               command_pwm=[float(v) for v in data.split()[1:3]] if sent is not None else None)
                    if evidence is not None:
                        row["junction_observation"] = evidence
                        row["applied_points_px"] = evidence["used_points"]
                        row["applied_point_prob"] = evidence["used_confidence"]
                        row["applied_road_prob"] = evidence["used_road"]
                    row["predict_end_mono_s"] = now
                    row["control_end_mono_s"] = control_done if drive else time.monotonic()
                    if control is not None and control.mode in ("auto", "measure"):
                        row["track_observation"] = control.observation
                        row["auto_state"] = control.cause
                    log.frame(row, frame, self._context())
                if disconnected:
                    break
                if now - last_ui >= 0.25:
                    stage = "preview_display"
                    state = "미리보기"
                    if drive:
                        state = ("주행 · PWM 좌 {:.2f} / 우 {:.2f} · 후보 {}".format(left, right, status)
                                 if command is not None else "대기 · " + status)
                    if evidence is not None:
                        points = np.asarray(evidence["used_points"])
                        scores = np.asarray(evidence["used_confidence"])
                        road = evidence["used_road"]
                    msg = "{} · 도로 {:.0%} · 가까운 점 {:.0%} · {}프레임".format(
                        state, road, scores[0], count)
                    if control is not None and control.mode == "auto":
                        import cv2
                        display_frame = frame.copy()
                        path = control.observation.get("path", [])
                        if path:
                            cv2.polylines(display_frame, [np.rint(path).astype(np.int32)], False, (40, 235, 180), 2)
                        ok, encoded = cv2.imencode(".jpg", display_frame)
                        if not ok:
                            raise RuntimeError("미리보기 인코딩 실패")
                        jpeg = encoded.tobytes()
                        msg = "{} · {}프레임".format(status if drive else state, count)
                    else:
                        jpeg = preview_jpeg(frame, points, scores, road)
                    self.loop.add_callback(self._ui, token, msg, jpeg)
                    last_ui = now
        except Exception as exc:
            reason = "오류 · {}".format(exc)
            log = self._log
            if log is not None:
                log.add(dict(kind="error", mono_s=time.monotonic(), stage=stage, run_frames=count,
                             error_type=type(exc).__name__, message=str(exc)))
        finally:
            with self.lock:
                child, self.child = self.child, None
                if child and not child.stdin.closed:
                    child.stdin.close()
            try:
                if child:
                    try:
                        child.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        child.terminate()
                        child.wait(timeout=3)
            finally:
                try:
                    if cam:
                        try:
                            log = self._log
                            if drive and self.stop_time is not None and log and log.clips:
                                # The motor worker has already exited. Collect only camera frames here.
                                while (not self.closed and self._log is log and not log.finished.is_set()
                                       and time.monotonic() <= self.stop_time + WINDOW_S + 0.08):
                                    frame, captured, pts = cam.read()
                                    if pts <= last_pts:
                                        raise RuntimeError("정지 후 카메라 프레임 시각 정체")
                                    last_pts = pts
                                    count += 1
                                    log.frame(dict(kind="post_stop_frame", frame=count, mono_s=time.monotonic(),
                                                   capture_mono_s=captured, camera_pts_ns=pts), frame, self._context())
                                    if captured >= self.stop_time + WINDOW_S:
                                        break
                        except Exception as exc:
                            if self._log:
                                self._log.add(dict(kind="clip_tail_error", mono_s=time.monotonic(), message=str(exc)))
                        finally:
                            cam.close()
                finally:
                    end = "사용자 정지" if token.is_set() else reason
                    if self._motor_reader is not None:
                        self._motor_reader.join(timeout=1)
                        self._motor_reader = None
                    self._finish_log(end, count, stage)
                    self.loop.add_callback(self._ui, token, "정지 · {} · {}프레임".format(end, count), None, True)


if __name__ == "__main__" and len(sys.argv) in (3, 4) and sys.argv[1] == "--motor":
    def terminate(*_):
        raise SystemExit(0)
    signal.signal(signal.SIGTERM, terminate)
    status = os.fdopen(int(sys.argv[3]), "w", encoding="utf-8", buffering=1) if len(sys.argv) == 4 else sys.stdout
    with os.fdopen(sys.stdin.fileno(), "rb", buffering=0, closefd=False) as commands:
        try:
            report = motor_reporter(status.fileno()) if len(sys.argv) == 4 else None
            motor_worker(commands, sys.argv[2], status=status, report=report)
        except Exception as exc:
            try:
                print("{}: {}".format(type(exc).__name__, exc), file=status, flush=True)
            except BrokenPipeError:
                pass
            sys.exit(1)
