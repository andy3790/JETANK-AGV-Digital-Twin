"""Finite camera trial. The only sink is 2B's in-memory motor double."""
from collections import Counter
from threading import Event, Thread
from time import monotonic, sleep
from uuid import uuid4

import numpy as np

from agv_system.control import Connected, Fault, Message
from agv_system.edge import DriveService, Frame, FrameFeed, MotorDouble, monotonic_ms
from agv_system.edge.demo import violations
from agv_system.edge.motor import local_stop
from agv_system.edge.rejoin import RejoinModel, read_profile, _source_policy
from agv_system.video import VideoPublisher, VideoReceiver


class NanoModel(RejoinModel):
    """The same normalization, softmax and MatDrive policy as the PC replay."""
    def __init__(self, folder):
        from .vision import MaskRunner, _build_core
        self._profile = read_profile(folder)
        self._module = _source_policy()
        engine = folder / "road.engine"
        if not engine.exists():
            _build_core(folder / "road.onnx", engine)
        self.runner = MaskRunner(engine)
        self.check_examples(folder)

    def _raw(self, bgr):
        logits = self.runner.raw(bgr)
        angle = self.runner.turn
        if angle is None or not abs(angle) <= 1.001 or logits.shape != (3, 56, 56):
            raise ValueError("invalid R12 output")
        return logits, angle


def pull_sample(sink):
    """Keep the two-second camera timeout without blocking the control thread."""
    until = monotonic() + 2
    while monotonic() < until:
        sample = sink.emit("try-pull-sample", 0)
        if sample is not None:
            return sample
        sleep(.002)
    return None


class CameraPump:
    """Read each frame once. Only this thread touches the camera after warm-up."""
    def __init__(self, camera, feed, boot):
        self.camera, self.feed, self.boot = camera, feed, boot
        self.done = Event()
        self.count = 0
        self.error = None

    def run(self):
        try:
            while not self.done.is_set():
                bgr, captured, pts = self.camera.read()
                self.count += 1
                self.feed.offer(Frame(self.boot, self.count, int(captured * 1000), bgr, pts, captured))
        except Exception as exc:
            self.error = str(exc)
            self.feed.offer(Fault("CAMERA_ERROR"))
        finally:
            self.camera.close()


class Viewer:
    """Pull via the real 3B loopback socket independently from inference."""
    def __init__(self, address, boot):
        self.receiver = VideoReceiver(address)
        self.boot = boot
        self.done = Event()
        self.count = self.last = 0
        self.error = None

    def run(self):
        import cv2
        try:
            while not self.done.is_set():
                frame = self.receiver.pull()
                if frame:
                    bgr = cv2.imdecode(np.frombuffer(frame.jpeg, np.uint8), cv2.IMREAD_COLOR)
                    if (frame.stamp.boot_id != self.boot or frame.stamp.frame_id <= self.last
                            or bgr is None or bgr.shape != (224, 224, 3)):
                        raise ValueError("unexpected JPEG or frame identity")
                    self.last = frame.stamp.frame_id
                    self.count += 1
                self.done.wait(.045)
        except Exception as exc:
            self.error = str(exc)


class Trial:
    """Scripted local operator and bounded counters, only for the finite mock run."""
    def __init__(self, boot, seconds, done):
        self.boot, self.seconds, self.done = boot, seconds, done
        self.begin = self.tick = self.status = None
        self.stage = 0
        self.pending = None
        self.rejected = []
        self.no_line = False
        self.states = Counter()
        self.reasons = Counter()
        self.views = self.inferred = self.applied = self.bad = self.stops = 0
        self.max_age_ms = self.last_applied = 0
        self.sent_stop = False
        self.confirmed = False

    def put_nowait(self, cycle):
        result = cycle.result
        self.status = result.status
        self.states[self.status.state.value] += 1
        if result.tick:
            self.tick = result.tick.tick_id
        for ack in result.acks:
            if self.pending is not None and ack.command_id == self.pending:
                if ack.result == "APPLIED":
                    self.pending = None
                elif (ack.result == "ABORTED" and ack.reason == "TRACK_NOT_ACQUIRED"
                      and self.stage == 4):
                    self.no_line = True
                    self.pending = None
                elif ack.result in ("ABORTED", "REJECTED"):
                    self.rejected.append(ack.reason)
        self.views += int(cycle.view is not None)
        if cycle.steering:
            self.inferred += 1
            age = cycle.ms - cycle.inference_frame.capture_ms
            self.max_age_ms = max(self.max_age_ms, age)
        for row in result.records:
            if row.type == "INHIBIT":
                self.reasons[row.reason] += 1
        self.bad += violations([cycle])
        for out in cycle.outputs:
            if out.reason == "stop" and self.sent_stop:
                self.stops += 1
            if any(out.pwm):
                self.applied += 1
                if (self.sent_stop or not cycle.steering or out.pwm != cycle.steering.pwm
                        or out.permit.frame_id <= self.last_applied):
                    self.bad += 1
                self.last_applied = out.permit.frame_id
        if self.stops and self.status.motor_output == "ZERO_CONFIRMED":
            self.confirmed = True

    def receive(self):
        now = monotonic()
        if self.begin is None:
            self.begin = now
            return [Connected("trial")]
        ms = int((now - self.begin) * 1000)
        if ms >= self.seconds * 1000:
            if not self.sent_stop:
                self.sent_stop = True
                return [local_stop("TRIAL_END")]
            if self.confirmed or ms >= self.seconds * 1000 + 350:
                self.done.set()
            return []
        if not self.tick:
            return []
        link = dict(boot_id=self.boot, connection_id="trial", session_id="screen", tick_id=self.tick)
        events = []
        if self.stage and self.tick != getattr(self, "echoed", None):
            events.append(Message("link/echo", link))
            self.echoed = self.tick
        plan = ((0, "CLAIM", {}), (65, "OPEN_RUN", dict(run_id="run", environment_id="mat", map_version=None)),
                (85, "SET_MODE", dict(run_id="run", mode="AUTO")),
                (125, "START_AUTO", dict(run_id="run", mission_id="follow", task="FOLLOW_LINE",
                                         loss_policy="STOP", max_pwm=.4)))
        # SET_MODE includes an asynchronous zero-output handshake. Never guess
        # when it is complete, even if a loop iteration took several frame periods.
        if (not self.pending and self.stage < len(plan) and ms >= plan[self.stage][0]
                and (self.stage != 3 or (self.status.state == "AUTO_READY" and self.views > 0))):
            _, op, args = plan[self.stage]
            self.pending = str(self.stage)
            events.append(Message("cmd/control", dict(**link, op=op, command_id=self.pending,
                                                      expected_rev=self.status.state_rev, **args)))
            self.stage += 1
        return events


def camera_trial(model, camera, seconds):
    boot = uuid4().hex
    done = Event()
    trial = Trial(boot, seconds, done)
    motor, feed = MotorDouble(), FrameFeed()
    pump = CameraPump(camera, feed, boot)
    reader = Thread(target=pump.run, name="camera", daemon=True)
    reader.start()
    try:
        with DriveService(boot, frames=feed, motor=motor, clock=monotonic_ms, records=trial,
                          policy_factory=lambda: model.new_policy(seconds=monotonic),
                          mock_max_pwm=.4) as service:
            with VideoPublisher(service.subscribe()) as publisher:
                viewer = Viewer(publisher.address, boot)
                client = Thread(target=viewer.run, name="viewer", daemon=True)
                client.start()
                try:
                    service.start(locked=False, checks_ok=True)
                    service.run(trial.receive, done)
                finally:
                    viewer.done.set()
                    client.join(1)
    finally:
        pump.done.set()
        reader.join(3)
    return dict(captured=pump.count, accepted=trial.views, inferred=trial.inferred,
                max_age_ms=trial.max_age_ms, jpeg=viewer.count, sent=publisher.stats.sent,
                mock_nonzero=trial.applied, violations=trial.bad, states=dict(trial.states),
                inhibits=dict(trial.reasons), rejected=trial.rejected, stop_confirmed=trial.confirmed,
                line_acquired="AUTO_ACTIVE" in trial.states, no_line=trial.no_line,
                final_pwm=motor.pwm, camera_error=pump.error, video_error=viewer.error,
                workers_closed=not (reader.is_alive() or client.is_alive()))


def camera_ok(r):
    # A stationary robot off the tape can still demonstrate a functioning
    # camera, inference and streaming pipeline. Never label this as tracking.
    if r["no_line"] and (r["line_acquired"] or r["mock_nonzero"]):
        return False
    return (r["inferred"] > 0 and 0 < r["jpeg"] <= r["sent"] and r["accepted"] > 0
            and not set(r["inhibits"]).difference({"TRACK_NOT_ACQUIRED", "TRACK_LOST"})
            and not r["camera_error"] and not r["video_error"] and r["workers_closed"]
            and not r["violations"] and not r["rejected"] and not any(r["final_pwm"]) and r["stop_confirmed"]
            and not set(r["states"]).intersection({"FAULT", "LINK_LOST", "STOP_LOCKED"}))
