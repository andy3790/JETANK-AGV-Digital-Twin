"""Camera and control endpoint. The normal launcher has no motor access."""
import argparse
import os
from contextlib import ExitStack
from pathlib import Path
from queue import Queue
import signal
from threading import Event, Thread
from time import monotonic

from agv_system.control import ChecksPassed, Fault
from agv_system.edge import DriveService, FrameFeed, MotorDouble, monotonic_ms
from agv_system.edge.motor import local_stop
from agv_system.edge.session_io import DrivePort, SessionStorage, drain, pump_history
from agv_system.transport.contract import EDGE, FIELD_SESSION, Packet, new_id
from agv_system.transport.edge import AgvAdapter
from agv_system.video import VideoPublisher
from agv_system.console.pwm import PwmTelemetry
from .link import DemoLink
from .runtime import CameraPump, NanoModel


class LeaseCheck:
    """Only attest a mock watchdog race, never an arbitrary device fault."""
    def __init__(self):
        self.expired = False
        self.zero_ms = None

    def observe(self, cycle):
        result = cycle.result
        status = result.status
        if "FAULT" not in status.inhibits:
            self.expired = False
        for record in result.records:
            if record.type == "INHIBIT":
                if record.reason in ("ECHO_TIMEOUT", "DISCONNECTED") and "LINK_LOST" in status.inhibits:
                    # Loss of the link may follow the expiry. Require a new
                    # confirmed stop and camera sample after this interruption.
                    self.zero_ms = None
                    continue
                self.expired = (record.reason == "MOTOR_LEASE_EXPIRED"
                                and any(w.reason == "lease_expired" and not any(w.pwm)
                                        for w in cycle.outputs))
        if (not self.expired or status.state != "FAULT"
                or status.inhibits not in (("FAULT",), ("FAULT", "LINK_LOST"))
                or status.motor_output != "ZERO_CONFIRMED" or result.permit or result.stop):
            self.zero_ms = None
        elif self.zero_ms is None:
            self.zero_ms = cycle.ms

    def ready(self, frame):
        return self.zero_ms is not None and frame is not None and frame.capture_ms > self.zero_ms


def control(drive, cycles, storage, broker, done, exiting, field=None, broker_port=1883):
    port = field if field is not None else DrivePort(drive)
    edge = AgvAdapter(port, now_ms=monotonic_ms())
    pwm = PwmTelemetry()
    lease = LeaseCheck()
    last_motion = "zero"
    link, online, retry_at = None, False, 0
    checked = queued = frame = previous = None
    try:
        while not done.is_set() and not exiting():
            now = monotonic_ms()
            if link and link.dead.is_set():
                if online:
                    edge.disconnected(now)
                print("broker disconnected", link.error, flush=True)
                link, online, retry_at = None, False, now + 1000
            if link is None and now >= retry_at:
                link = DemoLink(broker, edge.prepare(), edge.enqueue_stop, broker_port)
                link.start()
            if link and not online and link.ready.is_set() and not link.dead.is_set():
                edge.connected(now)
                online = True
                print("broker online", flush=True)
            if online:
                for packet in link.receive():
                    edge.receive(packet)
            events = list(drain(storage.replies))
            status = edge.status
            if ((status.state in ("LINK_LOST", "STOP_LOCKED", "BLOCKED")
                 or status.state == "FAULT" and lease.ready(frame))
                    and status.motor_output == "ZERO_CONFIRMED" and checked != status.drive_epoch
                    and frame and 0 <= now - frame.capture_ms < 200 and storage_worker_alive(storage)):
                checked = status.drive_epoch
                events.append(ChecksPassed())
            if not storage_worker_alive(storage):
                events.append(Fault("STORAGE_OFFLINE"))
                done.set()
            result = edge.step(now, *events, telemetry=dict(storage=storage.stats))
            if result.status.run_id:
                storage.recent_run = result.status.run_id
            for c in drain(cycles):
                lease.observe(c)
                for row in c.result.records:
                    if row.type in ("INHIBIT", "STOPPING", "ABORTED"):
                        print("control", row.occurred_ms, row.type, row.reason, flush=True)
                    storage.records.put_nowait(row)
                pwm.observe(c)
                for output in c.outputs:
                    p = output.permit
                    motion = (p.mock_motion or p.state.value) if p and any(output.pwm) else "zero"
                    if last_motion != motion:
                        print("FieldGate" if field else "MotorDouble", output.ms, motion, output.pwm, output.reason,
                              "requested", p.throttle if p and p.mock_motion else p.max_pwm if p else 0,
                              flush=True)
                        last_motion = motion
                if c.view:
                    frame = c.view
            if result.lock_write and queued != result.lock_write.request_id:
                storage.locks.put_nowait(result.lock_write)
                queued = result.lock_write.request_id
            if previous != result.status.state:
                previous = result.status.state
                print("state", previous, "output", result.status.motor_output, flush=True)
            if online:
                for packet in edge.outgoing():
                    if packet.name == "telemetry":
                        data = packet.read(EDGE)
                        data.update(pwm.fields(result.status, monotonic_ms()))
                        if frame:
                            data.update(frame_id=frame.frame_id, image_age_ms=now-frame.capture_ms)
                        packet = Packet.make("telemetry", data)
                    link.send(packet)
            pump_history(edge, storage, link.send if online else None, online)
            done.wait(.006)
    finally:
        if link:
            link.closing.set()
        port.step(monotonic_ms(), local_stop("BRIDGE_EXIT"))
        port.step(monotonic_ms())
        for c in drain(cycles):
            for row in c.result.records:
                storage.records.put_nowait(row)
        if link:
            link.thread.join(1.5)


def storage_worker_alive(storage):
    return storage.worker.is_alive() and not storage.stats.get("last_error")


def main():
    from .vision import Camera
    import cv2
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--broker", required=True)
    parser.add_argument("--broker-port", type=int, default=os.getenv("JETANK_BROKER_PORT", "1883"))
    parser.add_argument("--video-port", type=int, default=os.getenv("JETANK_VIDEO_PORT", "8089"))
    pad = parser.add_mutually_exclusive_group()
    pad.add_argument("--mock-pad", action="store_true")
    pad.add_argument("--field-pad", action="store_true")
    parser.add_argument("--video-ip", required=True)
    parser.add_argument("--runtime", type=Path, default=Path("../jetson9d"))
    args = parser.parse_args()
    if not all(1 <= port <= 65535 for port in (args.video_port, args.broker_port)):
        parser.error("invalid broker or video port")
    if args.field_pad != bool(FIELD_SESSION):
        parser.error("field operation requires a separate paired session")
    use_pad = args.mock_pad or args.field_pad
    cv2.setNumThreads(1)
    done = Event()
    # Signals can interrupt a wait on the same Event. Never take a lock here.
    exiting = False
    def halt(*unused):
        nonlocal exiting
        exiting = True

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, halt)
    model = NanoModel(args.runtime.resolve())
    boot, feed = new_id(), FrameFeed()
    motor, cycles = MotorDouble(auto_reply=not args.field_pad), Queue(128)
    storage = SessionStorage(Path("agv-data"), boot, Event())
    storage.worker = Thread(target=storage.run, daemon=True, name="spool")
    storage.worker.start()
    try:
        report = storage.boot.get(timeout=5)
        with ExitStack() as stack:
            field = None
            if args.field_pad:
                from .field_pad import FieldPort, field_channel
                conn = stack.enter_context(field_channel())
            drive = stack.enter_context(DriveService(
                          boot, frames=feed, motor=motor, clock=monotonic_ms, records=cycles,
                          policy_factory=lambda: model.new_policy(seconds=monotonic),
                          mock_max_pwm=1. if use_pad else .4, mock_pad=use_pad,
                          fresh_start=True))
            if args.field_pad:
                field = FieldPort(drive, motor, conn, lambda: exiting or done.is_set())
            drive.start(locked=report.locked, checks_ok=report.checks_ok,
                        interrupted_run_id=report.interrupted_run_id)
            motor._start_timer(done)
            with VideoPublisher(drive.subscribe(), (args.video_ip, args.video_port), peer=args.broker):
                pump = CameraPump(Camera(), feed, boot)
                reader = Thread(target=pump.run, daemon=True, name="camera")
                reader.start()
                try:
                    control(drive, cycles, storage, args.broker, done, lambda: exiting, field, args.broker_port)
                finally:
                    if field is not None:
                        conn.close()
                    pump.done.set()
                    reader.join(3)
                    print("camera", pump.count, pump.error, flush=True)
    finally:
        storage.shutdown.set()
        storage.worker.join(3)
        print("final gate PWM" if args.field_pad else "final mock PWM", motor.pwm, flush=True)


if __name__ == "__main__":
    main()
