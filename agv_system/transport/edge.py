"""AGV-side single-writer transport adapter. No motor, camera or storage IO."""
from collections import Counter, deque
from dataclasses import asdict
from queue import Empty, SimpleQueue

from agv_system.control import Connected, Controller, Disconnected, Message, Result
from agv_system.control.protocol import validate
from .contract import EDGE, SERVER, Outbox, Packet, TOPICS, new_id
from .history import History


class AgvAdapter:
    def __init__(self, controller: Controller, *, now_ms=0):
        self.controller = controller
        self.status = controller.step(now_ms).status
        self.connection_id = None
        self.history = History(EDGE)
        self.drops = Counter()
        self._online = False
        self._stops = SimpleQueue()
        self._commands = deque()
        self._samples = {}
        self._latest_tick = self._manual_tick = 0
        self._out = Outbox()
        self._snapshot_seq = 0

    def prepare(self):
        """Before CONNECT. Register the returned packet as the zero-delay will."""
        if self._online:
            raise RuntimeError("disconnect first")
        self.connection_id = new_id()
        return self.offline()

    def _availability(self, online):
        return dict(boot_id=self.status.boot_id, connection_id=self.connection_id,
                    online=online)

    def offline(self):
        return Packet.make("status/availability", self._availability(False))

    def connected(self, now_ms, *events):
        if self._online or not self.connection_id:
            raise RuntimeError("prepare a fresh connection")
        self._online = True
        self._last = {}
        self._out.put("status/availability", self._availability(True))
        return self.step(now_ms, Connected(self.connection_id), *events)

    def disconnected(self, now_ms, *events):
        # Honor already received STOP/LOCK_STOP in the same loss-policy decision.
        old = self.connection_id
        self._online = False
        self.connection_id = None
        self._commands.clear()
        self.history.reset()
        self._samples.clear()
        self._latest_tick = self._manual_tick = 0
        self._out = Outbox()
        return self.step(now_ms, Disconnected(old), *events)

    def enqueue_stop(self, packet: Packet):
        """MQTT worker handoff. Keep receiving stops through offline PUBACK."""
        if packet.name != "cmd/stop":
            return False
        try:
            data = packet.read(SERVER)
        except ValueError:
            return False
        self._stops.put(Message("cmd/stop", data))
        return True

    def receive(self, packet: Packet):
        if not self._online:
            return False
        try:
            packet.check(SERVER)
            name = packet.name
            if name == "cmd/stop":
                return self.enqueue_stop(packet)
            if name == "log/receipt":
                return self.history.enqueue(packet)
            msg = Message(name, packet.read(SERVER))
        except ValueError:
            self.drops["BAD_WIRE"] += 1
            return False
        if name == "cmd/control":
            self._commands.append(msg)
            return True
        old = self._samples.get(name)
        if old and self._sample_rank(msg) <= self._sample_rank(old):
            self.drops["STALE_SAMPLE"] += 1
            return False
        self._samples[name] = msg
        return True

    def _sample_rank(self, msg):
        """Choose one candidate per topic. 2A still checks it at execution time."""
        d, s = msg.payload, self.status
        if (validate(msg.topic, d) or d["boot_id"] != s.boot_id
                or d["connection_id"] != s.connection_id or d["session_id"] != s.session_id
                or not 0 < d["tick_id"] <= self._latest_tick):
            return ()
        if msg.topic == "link/echo":
            return (d["tick_id"],)
        if (d["run_id"] != s.run_id or d["drive_epoch"] != s.drive_epoch
                or d["seq"] <= s.last_manual_seq or d["tick_id"] < self._manual_tick):
            return ()
        if s.state == "MANUAL_READY":
            if (d["tick_id"] == self._manual_tick
                    or (d["deadman"] and not s.manual_armed)
                    or (not d["deadman"] and (d["throttle"] or d["steering"]))):
                return ()
        # An active release ends this epoch. A subsequent press must rearm
        # in the next epoch, even if it arrives before the next loop iteration.
        release = s.state == "MANUAL_ACTIVE" and not d["deadman"]
        return release, d["tick_id"], d["seq"]

    def _due(self, name, now_ms):
        return name not in self._last or now_ms - self._last[name] >= TOPICS[name].period_ms

    def _sample(self, name, now_ms, data):
        try:
            self._out.put(name, data)
        except (ValueError, TypeError, RecursionError):
            # Optional sensor data must never prevent return of a stop request.
            self.drops["BAD_SAMPLE"] += 1
        self._last[name] = now_ms

    def step(self, now_ms, *events, telemetry=None, perception=None) -> Result:
        """Batch simultaneous local events with network inputs. Return 2A result."""
        before = self.status
        inputs = []
        while True:
            try:
                inputs.append(self._stops.get_nowait())
            except Empty:
                break
        inputs.extend((*events, *self._commands, *self._samples.values()))
        manual = self._samples.get("cmd/manual")
        self._commands.clear()
        self._samples.clear()
        result = self.controller.step(now_ms, *inputs)
        self.status = s = result.status
        # Mirror only the tick boundary visible through the public 2A result.
        # A rejected packet cannot advance it merely by arriving.
        if s.drive_epoch != before.drive_epoch:
            self._manual_tick = self._latest_tick
        elif manual and s.last_manual_seq > before.last_manual_seq:
            self._manual_tick = manual.payload["tick_id"]
        self.drops.update(result.drops)
        if not self._online:
            return result
        if result.tick:
            self._latest_tick = result.tick.tick_id
        for ack in result.acks:
            self._out.put("ack", asdict(ack))
        for record in result.records:
            self._out.put("event", asdict(record))

        if (self._due("status/state", now_ms) or result.acks
                or (s.state == "MANUAL_READY" and before.last_manual_seq != s.last_manual_seq)
                or (before.state_rev, before.link_ok, before.manual_armed)
                != (s.state_rev, s.link_ok, s.manual_armed)):
            self._snapshot_seq += 1
            self._out.put("status/state", dict(asdict(s), snapshot_seq=self._snapshot_seq))
            self._last["status/state"] = now_ms
        # When a transition and a tick coincide, the new revision must reach the
        # console before its tick. Otherwise the old snapshot becomes unusable
        # between MQTT reads and an active operator loses the displayed frame.
        if result.tick:
            self._out.put("link/tick", asdict(result.tick))
        if self._due("telemetry", now_ms):
            data = dict(frame_id=None, requested_pwm=None, returned_pwm=None,
                        image_age_ms=None, inference_ms=None, deadline_misses=None,
                        measured_speed=None)
            if isinstance(telemetry, dict):
                data.update(telemetry)
            data.update(boot_id=s.boot_id, connection_id=s.connection_id,
                        state_rev=s.state_rev, last_manual_seq=s.last_manual_seq,
                        drops=dict(self.drops))
            self._sample("telemetry", now_ms, data)
        if perception is not None and self._due("perception", now_ms):
            if not isinstance(perception, dict) or perception.get("boot_id") != s.boot_id:
                self.drops["BAD_SAMPLE"] += 1
            else:
                self._sample("perception", now_ms, dict(perception, connection_id=s.connection_id))
        return result

    def outgoing(self):
        return self._out.drain()
