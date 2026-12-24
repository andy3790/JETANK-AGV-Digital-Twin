"""Run the Phase 10 link and cloud faults without addressing either live client."""
from contextlib import contextmanager
import socket
from subprocess import DEVNULL, Popen
from threading import Event
from time import sleep, monotonic
from unittest.mock import patch

import numpy as np
from PySide6.QtCore import QBuffer, QIODevice, Qt
from PySide6.QtGui import QImage

from agv_system.console import demo
from agv_system.console.runtime import start_worker
from agv_system.edge.motor import ZERO
from agv_system.storage import LocalFirebase
from agv_system.transport import EDGE, MqttLink, initialize
from agv_system.video.stream import FrameStamp, VideoFrame


@contextmanager
def broker(root):
    """Only the test broker owns this ephemeral listener. No external address option."""
    initialize()
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    if port in (1883, 8883):
        raise RuntimeError("reserved broker port")
    config = root / "loopback.conf"
    config.write_text(f"listener {port} 127.0.0.1\nallow_anonymous true\n"
                      "set_tcp_nodelay true\npersistence false\n")
    with Popen(["/usr/sbin/mosquitto", "-c", str(config)], stdout=DEVNULL, stderr=DEVNULL) as proc:
        try:
            for _ in range(100):
                sleep(.025)
                if proc.poll() is not None:
                    raise RuntimeError("isolated broker startup failed")
                try:
                    with socket.create_connection(("127.0.0.1", port), timeout=.1):
                        break
                except OSError:
                    continue
            else:
                raise RuntimeError("broker not ready")
            yield port
        finally:
            if proc.poll() is None:
                proc.terminate()


class Cloud(LocalFirebase):
    """One unavailable period and one lost response after a durable write."""
    def __init__(self):
        super().__init__()
        self.failure = "OFFLINE"
        self.failures = 0
        self.lost_key = None
        self.recovered = False

    def lookup(self, key):
        if self.failure:
            self.failures += 1
        found = super().lookup(key)
        if found and key == self.lost_key:
            self.recovered = True
        return found

    def put(self, job):
        super().put(job)
        if self.lost_key is None:
            self.lost_key = job.item["item_id"]
            raise TimeoutError("injected response loss")


class Edge:
    """Use the 4B synthetic camera and policy, replacing its in-memory link with MQTT 5."""
    def __init__(self, console, port):
        self.console, self.port = console, port
        self.cut, self.restored = Event(), Event()
        self.boot = demo.new_id()
        self.connections = []
        self.motor = demo.MotorDouble()
        self.endpoint = self.pipe = self.error = None
        self.storage_error = None
        self.storage_alive = False
        self.transitions = []
        self.nonzero = 0
        self.by_mode = {}
        self.manual_age_ms = []
        self.stops = []
        self.rejections = []
        self.ticks = {}
        self.steps = 0
        self.step_max_ms = 0.
        self.frame = np.zeros((224, 224, 3), np.uint8)
        picture = QImage(224, 224, QImage.Format_RGB32)
        picture.fill(Qt.darkBlue)
        buffer = QBuffer()
        buffer.open(QIODevice.WriteOnly)
        if not picture.save(buffer, "JPEG"):
            raise RuntimeError("test image encoding")
        self.jpeg = bytes(buffer.data())

    def clock(self):
        return self.console.clock() + 10_000

    def step(self, _now, *events):
        start = monotonic()
        cycle = self.drive.step(*events)
        self.stops.extend(r.reason for r in cycle.result.records if r.type == "STOPPING")
        if cycle.result.drops:
            self.rejections.append(dict(state=cycle.result.status.state,
                                        topics=[e.topic for e in events if hasattr(e, "topic")],
                                        session=bool(cycle.result.status.session_id),
                                        reasons=list(cycle.result.drops)))
        if cycle.result.tick:
            self.ticks[cycle.result.tick.tick_id] = start
            if len(self.ticks) > 64:
                del self.ticks[next(iter(self.ticks))]
        for event in events:
            if getattr(event, "topic", None) == "cmd/manual":
                tick = event.payload["tick_id"]
                if tick in self.ticks:
                    self.manual_age_ms.append(round(1000 * (start - self.ticks[tick]), 1))
        self.steps += 1
        self.step_max_ms = max(self.step_max_ms, (monotonic() - start) * 1000)
        name = cycle.result.status.state
        if name not in self.transitions[-1:]:
            self.transitions.append(name)
        outputs = sum(o.pwm != ZERO for o in cycle.outputs)
        if outputs:
            self.by_mode[name] = self.by_mode.get(name, 0) + outputs
            self.nonzero += outputs
        return cycle.result

    def link(self, connected):
        if connected:
            self.pipe = MqttLink(EDGE, "127.0.0.1", self.port, demo=True,
                                 will=self.endpoint.offline(), on_stop=self.endpoint.enqueue_stop)
            self.connections.append(self.endpoint.connection_id)
            if len(self.connections) > 1:
                self.restored.set()
        elif self.pipe:
            self.pipe.abort()
            self.pipe = None

    def outgoing(self):
        return self.pipe.poll() if self.pipe else ()

    def inbox(self):
        # The MQTT pull above already includes log/receipt.
        return ()

    def receive(self, packet):
        self.pipe.publish(packet)

    def capture(self, number):
        if self.pipe:
            self.console.offer_video(VideoFrame(FrameStamp(self.boot, number, self.clock()), self.jpeg))
        return self.frame

    def run(self, root, shutdown):
        feed, cycles = demo.FrameFeed(), demo.SimpleQueue()
        storage = demo.DemoStorage(root, self.boot, shutdown)
        worker = start_worker(storage.run)
        try:
            report = storage.boot.get(timeout=4)
            with demo.DriveService(self.boot, frames=feed, motor=self.motor, clock=self.clock,
                                   records=cycles, policy_factory=lambda: demo.synthetic_policy,
                                   mock_max_pwm=.35) as self.drive:
                self.drive.start(locked=report.locked, checks_ok=report.checks_ok)
                self.motor._start_timer(shutdown)
                self.endpoint = demo.AgvAdapter(self, now_ms=self.clock())
                with patch.object(demo, "synthetic_frame", self.capture):
                    demo._simulate(self, self, shutdown, self.cut, storage, self.endpoint,
                                   feed, cycles, self.clock, self.boot)
        except Exception as exc:
            self.error = repr(exc)
            raise
        finally:
            self.link(False)
            shutdown.set()
            worker.join(3)
            self.storage_alive = worker.is_alive()
            self.storage_error = storage.stats.get("last_error")
