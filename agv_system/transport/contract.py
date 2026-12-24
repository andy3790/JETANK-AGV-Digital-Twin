"""MQTT 5 wire contract. Incoming packets must already have passed broker ACLs."""
from collections import deque
from dataclasses import dataclass
import json
import os
import re
from uuid import uuid4

DEVICE = "AGV_01"
PREFIX = f"jetank/v1/agv/{DEVICE}/"
FIELD_SESSION = os.environ.get("JETANK_FIELD_SESSION", "")
if FIELD_SESSION:
    if not re.fullmatch("[0-9a-f]{32}", FIELD_SESSION):
        raise ValueError("invalid field session")
    # A fresh, explicitly paired launcher on both devices is required.
    # A demo client or an earlier field run never reaches these topics.
    PREFIX = "jetank/field/pad/" + FIELD_SESSION + "/" + DEVICE + "/"
EDGE, SERVER = "edge-AGV_01", "rpi-control-01"
KEEP_ALIVE = 5
SESSION_EXPIRY = WILL_DELAY = 0
CLEAN_START = True
SUB_OPTIONS = 0x20 | 0x08  # retain handling 2, retain as published
MAX_BATCH = 32768


@dataclass(frozen=True)
class Topic:
    publisher: str
    qos: int
    retain: bool = False
    expiry: int | None = None
    period_ms: int | None = None


TOPICS = {
    "cmd/control": Topic(SERVER, 1, expiry=1),
    "cmd/manual": Topic(SERVER, 0, period_ms=50),
    "cmd/stop": Topic(SERVER, 1, expiry=1),
    "link/tick": Topic(EDGE, 0, period_ms=50),
    "link/echo": Topic(SERVER, 0, period_ms=100),
    "status/availability": Topic(EDGE, 1, retain=True),
    "status/state": Topic(EDGE, 1, period_ms=1000),
    "ack": Topic(EDGE, 1),
    "telemetry": Topic(EDGE, 0, period_ms=200),
    "perception": Topic(EDGE, 0, period_ms=100),
    "event": Topic(EDGE, 1),
    "log/batch": Topic(EDGE, 1),
    "log/receipt": Topic(SERVER, 1),
}


def new_id():
    return str(uuid4())


def identifier(value):
    return isinstance(value, str) and bool(value.strip())


def uint(value):
    return type(value) is int and value >= 0


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON key")
    return result


def _encode(data):
    if type(data) is not dict:
        raise ValueError("object required")
    return json.dumps(data, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).encode("utf-8")


@dataclass(frozen=True)
class Packet:
    topic: str
    payload: bytes
    qos: int
    retain: bool
    expiry: int | None

    @classmethod
    def make(cls, name, data):
        spec = TOPICS[name]
        packet = cls(PREFIX + name, _encode(data), spec.qos, spec.retain, spec.expiry)
        packet.check(spec.publisher)
        return packet

    @property
    def name(self):
        return self.topic.removeprefix(PREFIX)

    def check(self, publisher):
        spec = TOPICS.get(self.name)
        if (not self.topic.startswith(PREFIX) or not spec or spec.publisher != publisher
                or self.qos != spec.qos or self.retain is not spec.retain
                or self.expiry != spec.expiry):
            raise ValueError("wrong route or publish flags")
        if self.name in ("log/batch", "log/receipt") and len(self.payload) > MAX_BATCH:
            raise ValueError("history packet exceeds 32 KiB")

    def read(self, publisher):
        self.check(publisher)
        try:
            data = json.loads(self.payload.decode("utf-8"), object_pairs_hook=_unique)
            _encode(data)  # reject arrays, nonfinite floats and unpaired surrogates
            return data
        except RecursionError as exc:
            raise ValueError("JSON too deeply nested") from exc


class Outbox:
    """Drain realtime and history independently. Never hold a lock over IO."""

    def __init__(self):
        self.stops = deque()
        self.commands = deque()
        self.replies = deque()
        self.samples = {}

    def put(self, name, data):
        packet = Packet.make(name, data)
        if name == "cmd/stop":
            self.stops.append(packet)
        elif name == "cmd/control":
            self.commands.append(packet)
        elif TOPICS[name].period_ms:
            self.samples[name] = packet
        else:
            self.replies.append(packet)

    def cancel_inputs(self):
        self.commands.clear()
        for name in ("cmd/manual", "link/echo"):
            self.samples.pop(name, None)

    def drain(self):
        packets = [*self.stops, *self.commands, *self.samples.values(), *self.replies]
        self.stops.clear()
        self.commands.clear()
        self.samples.clear()
        self.replies.clear()
        return packets
