"""On-device camera benchmark; driving is an explicit opt-in, never the default."""
import json
import threading
import time
from pathlib import Path
import numpy as np

from .common import digest, read_json, require_new, write_json
from .controller import choose, validate_drive
from .nano import TRTRunner, percentiles, probe
from .preprocess import preprocess


class GstCamera:
    def __init__(self, fps=21):
        import gi
        gi.require_version("Gst", "1.0")
        gi.require_version("GstVideo", "1.0")
        from gi.repository import Gst, GstVideo
        self.Gst, self.GstVideo = Gst, GstVideo
        Gst.init(None)
        # Stock Jetbot full-frame path. This must match the measured camera profile.
        pipeline = ("nvarguscamerasrc ! video/x-raw(memory:NVMM),width=816,height=616,format=NV12,framerate={0}/1 ! "
                    "nvvidconv ! video/x-raw,width=224,height=224,format=BGRx ! videoconvert ! "
                    "video/x-raw,format=BGR ! appsink name=frames max-buffers=1 drop=true sync=false").format(fps)
        self.pipeline = Gst.parse_launch(pipeline)
        self.sink = self.pipeline.get_by_name("frames")
        if self.pipeline.set_state(Gst.State.PLAYING) == Gst.StateChangeReturn.FAILURE:
            raise RuntimeError("Camera pipeline failed to start")

    def read(self):
        Gst = self.Gst
        sample = self.sink.emit("try-pull-sample", 2 * Gst.SECOND)
        if sample is None:
            raise RuntimeError("Camera timed out; check sensor/capture mode")
        buffer = sample.get_buffer()
        if buffer.pts == Gst.CLOCK_TIME_NONE:
            raise RuntimeError("Timestamped camera frames are required")
        info = self.GstVideo.VideoInfo()
        if not info.from_caps(sample.get_caps()) or (info.width, info.height) != (224, 224):
            raise RuntimeError("Unexpected camera caps")
        ok, mapped = buffer.map(Gst.MapFlags.READ)
        if not ok:
            raise RuntimeError("Cannot map camera frame")
        try:
            pixels = np.frombuffer(mapped.data, np.uint8).reshape(info.height, info.stride[0])[:, :224 * 3].reshape(224, 224, 3).copy()
        finally:
            buffer.unmap(mapped)
        frame_clock = self.pipeline.get_base_time() + buffer.pts
        age = (self.pipeline.get_clock().get_time() - frame_clock) / Gst.SECOND
        if age < -0.005:
            raise RuntimeError("Camera timestamp is in a different clock domain")
        return pixels, time.monotonic() - max(0.0, age), int(buffer.pts)

    def close(self):
        self.pipeline.set_state(self.Gst.State.NULL)


class MotorOwner:
    """The only motor writer; expires commands even while inference is blocked."""
    def __init__(self):
        import fcntl
        self.lockfile = open("/tmp/jetank_mobilenetv2_motor.lock", "w")
        fcntl.flock(self.lockfile, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.guard = threading.Lock()
        self.quit = threading.Event()
        self.latest, self.error, self.acks = None, None, []
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        robot = None
        sent_id = None
        try:
            from jetbot import Robot
            robot = Robot()
            while not self.quit.is_set():
                with self.guard:
                    item = self.latest
                if item is None or time.monotonic() >= item["expires"]:
                    robot.stop()
                elif item["id"] != sent_id:
                    robot.set_motors(item["command"]["left_pwm"], item["command"]["right_pwm"])
                    sent_id = item["id"]
                    with self.guard:
                        self.acks.append({"id": sent_id, "capture_to_motor_write_ms": (time.monotonic() - item["capture_at"]) * 1000})
                self.quit.wait(0.01)
        except Exception as exc:
            self.error = str(exc)
        finally:
            if robot is not None:
                robot.stop()

    def submit(self, command, frame_id, capture_at, max_age):
        if self.error:
            raise RuntimeError("Motor writer failed: " + self.error)
        with self.guard:
            self.latest = {"command": command, "id": frame_id, "capture_at": capture_at, "expires": capture_at + max_age}

    def close(self):
        self.quit.set()
        self.thread.join(timeout=3)
        self.lockfile.close()


def live_camera(engine, calibration_file, output_dir, seconds=60, fps=21, drive=False, warmup=20):
    require_new(output_dir)
    runner = TRTRunner(engine)
    spec = runner.meta["contract"]
    if digest(spec) != runner.meta["contract_hash"]:
        raise ValueError("Engine contract fingerprint mismatch")
    calibration = read_json(calibration_file)
    if drive:
        validate_drive(calibration, spec, runner.meta["model_hash"])
        if set(runner.meta.get("trained_tasks", [])) != {"collision", "road"} or runner.meta.get("initialization") != "IMAGENET1K_V2" or runner.meta.get("smoke_limited", False):
            raise ValueError("Untrained/random/smoke artifacts cannot drive the robot")
    directory = Path(output_dir)
    directory.mkdir(parents=True)
    camera, motors = None, None
    records = []
    try:
        camera = GstCamera(fps)
        if drive:
            motors = MotorOwner()
        start = time.monotonic()
        previous_pts = None
        index = 0
        with (directory / "frames.jsonl").open("w", encoding="utf-8") as log:
            while time.monotonic() - start < seconds:
                frame, capture_at, pts = camera.read()
                if previous_pts is not None and pts <= previous_pts:
                    raise RuntimeError("Camera frame timestamp did not advance")
                previous_pts = pts
                processing_start = time.monotonic()
                image = preprocess(frame, spec, color="BGR")
                from .common import action_conditioned
                from .motion import candidates
                motions = candidates(spec, [0.,0.]) if action_conditioned(spec) else None
                # v6 live camera is a stationary, no-motor benchmark until a
                # measured ego-state source and pivot safety are integrated.
                outputs = runner(image, motions[None]) if motions is not None else runner(image)
                command = choose(outputs, spec, calibration, time.monotonic() - capture_at, runner.meta["model_hash"], motions=motions)
                if index < warmup:
                    from .controller import stop
                    command = stop("warmup")
                if motors:
                    motors.submit(command, index, capture_at, calibration["max_frame_age_s"])
                row = {"id": index, "camera_pts_ns": pts, "capture_to_decision_ms": (time.monotonic() - capture_at) * 1000,
                       "preprocess_inference_control_ms": (time.monotonic() - processing_start) * 1000,
                       "warmup": index < warmup, "command": command}
                log.write(json.dumps(row, allow_nan=False) + "\n")
                log.flush()
                if index >= warmup:
                    records.append(row)
                index += 1
    finally:
        if motors:
            motors.close()
        if camera:
            camera.close()
    if not records:
        raise ValueError("No post-warmup samples collected; extend --seconds")
    report = {"drive_enabled": drive, "frames": len(records), "capture_to_decision_ms": percentiles([r["capture_to_decision_ms"] for r in records]),
              "processing_ms": percentiles([r["preprocess_inference_control_ms"] for r in records]), "environment": probe(),
              "timestamp_scope": "GStreamer sensor buffer PTS to host decision/write. Sensor timestamp accuracy and physical actuator response must be measured separately.",
              "model_hash": runner.meta["model_hash"], "contract_hash": runner.meta["contract_hash"]}
    if motors:
        acks = [r for r in motors.acks if r["id"] >= warmup]
        if acks:
            report["capture_to_motor_write_ms"] = percentiles([r["capture_to_motor_write_ms"] for r in acks])
        report["motor_error"] = motors.error
    try:
        import resource
        report["process_peak_rss_kib"] = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    except ImportError:
        pass
    write_json(directory / "report.json", report)
    return report
