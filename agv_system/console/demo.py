"""Offline integration double using 2B DriveService and real 3A/3B/4A public APIs."""
from queue import SimpleQueue

import numpy as np

from agv_system.control import ChecksPassed
from agv_system.edge import DriveService, Frame, FrameFeed, MotorDouble, Steering
from agv_system.edge.session_io import DrivePort, SessionStorage as DemoStorage, drain, exchange_history
from agv_system.transport import AgvAdapter, EDGE, Packet, new_id
from agv_system.video import VideoPublisher, VideoReceiver

from .runtime import start_worker, video_loop
from .pwm import PwmTelemetry


def synthetic_policy(_frame, speed, _clock):
    return Steering(True, (.8 * speed, speed), "synthetic")


def synthetic_frame(number):
    import cv2

    image = np.full((224, 224, 3), (38, 52, 61), dtype=np.uint8)
    for y in range(0, 224, 22):
        cv2.line(image, (0, y), (224, y), (46, 61, 70), 1)
    for x in range(0, 224, 22):
        cv2.line(image, (x, 0), (x, 224), (46, 61, 70), 1)
    bend = (number // 3) % 31 - 15
    path = np.array([[111, 224], [111, 160], [117 + bend, 112], [140 + bend, 62],
                     [165 + bend, 12]], dtype=np.int32)
    cv2.polylines(image, [path], False, (50, 90, 100), 21, cv2.LINE_AA)
    cv2.polylines(image, [path], False, (128, 217, 237), 6, cv2.LINE_AA)
    cv2.putText(image, f"SIM {number:06}", (12, 27), cv2.FONT_HERSHEY_SIMPLEX,
                .44, (210, 230, 236), 1, cv2.LINE_AA)
    return image


def run_demo(console, history, root, shutdown, *, disconnected=None):
    """Separate control worker. Optional Event injects an operations-link break in tests."""
    boot, feed, motor, cycles = new_id(), FrameFeed(), MotorDouble(), SimpleQueue()
    storage = DemoStorage(root, boot, shutdown)
    worker = start_worker(storage.run)
    # Distinct AGV and RPi clock origins, even when both run in one process.
    clock = lambda: console.clock() + 10_000
    report = storage.boot.get(timeout=5)
    with DriveService(
        boot, frames=feed, motor=motor, clock=clock, records=cycles,
        policy_factory=lambda: synthetic_policy, mock_max_pwm=.35
    ) as drive:
        drive.start(locked=report.locked, checks_ok=report.checks_ok,
                    interrupted_run_id=report.interrupted_run_id)
        edge = AgvAdapter(DrivePort(drive), now_ms=clock())
        with VideoPublisher(drive.subscribe(), clock=clock) as video:
            receiver = VideoReceiver(video.address)
            reader = start_worker(video_loop, console, receiver, shutdown)
            try:
                _simulate(console, history, shutdown, disconnected, storage, edge, feed,
                          cycles, clock, boot)
            finally:
                shutdown.set()
                reader.join(1)
                worker.join(2)
                console.link(False)


def _simulate(console, history, shutdown, disconnected, storage, edge, feed,
              cycles, clock, boot):
    counter = capture = 0
    online = False
    pwm = PwmTelemetry()
    checked_epoch = None
    queued_lock = None
    while not shutdown.is_set():
        now = clock()
        available = disconnected is None or not disconnected.is_set()
        if available and not online:
            edge.prepare()
            console.link(True)
            edge.connected(now, ChecksPassed())
            online = True
        elif online and not available:
            console.link(False)
            edge.disconnected(now)
            online = False
        if now >= capture:
            counter += 1
            feed.offer(Frame(boot, counter, now, synthetic_frame(counter)))
            capture = now + 50
        for packet in console.outgoing():
            if online:
                edge.receive(packet)
        local_events = list(drain(storage.replies))
        status = edge.status
        if (status.state in {"LINK_LOST", "STOP_LOCKED"} and status.motor_output == "ZERO_CONFIRMED"
                and status.drive_epoch != checked_epoch):
            # This attestation is for the motor double and synthetic camera only.
            checked_epoch = status.drive_epoch
            local_events.append(ChecksPassed())
        report = edge.step(now, *local_events, telemetry=dict(storage=storage.stats))
        if report.status.run_id:
            storage.recent_run = report.status.run_id
        for cycle in drain(cycles):
            for record in cycle.result.records:
                storage.records.put(record)
            pwm.observe(cycle)
        if report.lock_write and report.lock_write.request_id != queued_lock:
            queued_lock = report.lock_write.request_id
            storage.locks.put(report.lock_write)
        if online:
            for packet in edge.outgoing():
                if packet.name == "telemetry":
                    # Bind the 3A sample to the output observed after this 2B step.
                    packet = Packet.make(packet.name, packet.read(EDGE) | pwm.fields(report.status, clock()))
                console.receive(packet)
        exchange_history(edge, history, storage, console.receive, online)
        shutdown.wait(.012)
