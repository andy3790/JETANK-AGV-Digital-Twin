"""Small synchronous libmosquitto 2.x binding for one clean MQTT 5 connection.

No network thread or automatic reconnection. Run on the network worker, never
on the output watchdog. Callback data is copied before libmosquitto frees it.
"""
import ctypes as c
from ctypes.util import find_library
from functools import cache
import os
from pathlib import Path
from time import monotonic

from .contract import (
    CLEAN_START, EDGE, KEEP_ALIVE, PREFIX, SERVER, SESSION_EXPIRY, SUB_OPTIONS,
    TOPICS, WILL_DELAY, Packet,
)

P, I, B, S, U = c.c_void_p, c.c_int, c.c_bool, c.c_char_p, c.c_uint32
PI = c.POINTER(I)
MESSAGE_EXPIRY, SESSION_INTERVAL, WILL_INTERVAL = 2, 17, 24
MOSQ_OPT_TCP_NODELAY = 11


class _Message(c.Structure):
    _fields_ = [("mid", I), ("topic", S), ("payload", P), ("length", I),
                ("qos", I), ("retain", B)]


_CALLBACKS = {
    "connect": c.CFUNCTYPE(None, P, P, I, I, P),
    "subscribe": c.CFUNCTYPE(None, P, P, I, I, PI, P),
    "publish": c.CFUNCTYPE(None, P, P, I, I, P),
    "message": c.CFUNCTYPE(None, P, P, c.POINTER(_Message), P),
}


def _check(code):
    if code:
        raise ConnectionError(f"libmosquitto error {code}")


@cache
def _api():
    if os.name == "nt":
        base = Path(os.environ["ProgramFiles"]) / "Mosquitto"
        lib = c.CDLL(str(base / "mosquitto.dll"))
    else:
        lib = c.CDLL(find_library("mosquitto") or "libmosquitto.so.1")
    # Mosquitto 2.1 split the property helpers into a common library.
    props = lib
    if not hasattr(lib, "mosquitto_property_add_int32"):
        props = c.CDLL(str(base / "mosquitto_common.dll") if os.name == "nt"
                       else find_library("mosquitto_common") or "libmosquitto_common.so.1")

    def bind(name, result, *args):
        source = props if name.startswith("property_") else lib
        func = getattr(source, "mosquitto_" + name)
        func.restype, func.argtypes = result, list(args)
        setattr(lib, name, func)

    bind("lib_init", I)
    bind("new", P, S, B, P)
    bind("destroy", None, P)
    bind("int_option", I, P, I, I)
    bind("tls_set", I, P, S, S, S, S, P)
    bind("will_set_v5", I, P, S, I, S, I, B, P)
    bind("connect_bind_v5", I, P, S, I, I, S, P)
    bind("disconnect_v5", I, P, I, P)
    bind("loop", I, P, I, I)
    bind("publish_v5", I, P, PI, S, I, S, I, B, P)
    bind("subscribe_v5", I, P, PI, S, I, I, P)
    bind("property_add_int32", I, c.POINTER(P), I, U)
    bind("property_free_all", None, c.POINTER(P))
    bind("property_read_int32", P, P, I, c.POINTER(U), B)
    for name, callback in _CALLBACKS.items():
        bind(name + "_v5_callback_set", None, P, callback)
    _check(lib.lib_init())
    return lib


def initialize():
    """Load and initialize the native library once before starting workers."""
    _api()


class MqttLink:
    """Construct after preparing a new will. Never reuse after IO errors."""

    def __init__(self, role, host, port, *, demo=False, ca=None, cert=None, key=None,
                 will=None, on_stop=None):
        if demo:
            if any(v is not None for v in (ca, cert, key)):
                raise ValueError("demo MQTT does not take certificates")
        elif not all((ca, cert, key)):
            raise ValueError("select demo MQTT or supply all TLS files")
        if role not in (EDGE, SERVER) or (role == EDGE) != (will is not None):
            raise ValueError("edge requires a will, server has none")
        if will is not None and (will.name != "status/availability"
                                 or will.read(EDGE)["online"] is not False):
            raise ValueError("invalid will")
        if role == EDGE and not callable(on_stop):
            raise ValueError("EDGE requires AgvAdapter.enqueue_stop")
        self._on_stop = on_stop
        self.role = role
        self._will = will
        self._lib = _api()
        self._client = self._lib.new(role.encode(), CLEAN_START, None)
        if not self._client:
            raise ConnectionError("mosquitto_new failed")
        self._connected = False
        self._subscriptions = {}
        self._inflight = set()
        self._callbacks = []
        self._incoming = []
        self._error = None
        try:
            for name, signature in _CALLBACKS.items():
                cb = signature(self._guard(getattr(self, "_on_" + name)))
                self._callbacks.append(cb)
                getattr(self._lib, name + "_v5_callback_set")(self._client, cb)
            _check(self._lib.int_option(self._client, 1, 5))  # protocol version
            # A short echo is often immediately followed by a separate manual input.
            _check(self._lib.int_option(self._client, MOSQ_OPT_TCP_NODELAY, 1))
            if not demo:
                _check(self._lib.tls_set(self._client, os.fsencode(ca), None,
                                         os.fsencode(cert), os.fsencode(key), None))
            if will:
                props = self._property(WILL_INTERVAL, WILL_DELAY)
                rc = self._lib.will_set_v5(self._client, will.topic.encode(),
                                            len(will.payload), will.payload, 1, True, props)
                if rc:  # ownership transfers to the library only on success
                    self._lib.property_free_all(c.byref(props))
                    _check(rc)
            props = self._property(SESSION_INTERVAL, SESSION_EXPIRY)
            try:
                _check(self._lib.connect_bind_v5(self._client, host.encode(), port,
                                                 KEEP_ALIVE, None, props))
            finally:
                self._lib.property_free_all(c.byref(props))
            self._wait(lambda: self._connected)
            for name, spec in TOPICS.items():
                if spec.publisher != role:
                    mid = I()
                    _check(self._lib.subscribe_v5(self._client, c.byref(mid),
                                                  (PREFIX + name).encode(), spec.qos,
                                                  SUB_OPTIONS, None))
                    self._subscriptions[mid.value] = spec.qos
            self._wait(lambda: not self._subscriptions)
        except BaseException:
            self.abort()
            raise

    def _property(self, identifier, value):
        props = P()
        _check(self._lib.property_add_int32(c.byref(props), identifier, value))
        return props

    def _guard(self, callback):
        def invoke(client, user, *args):
            try:
                callback(*args)
            except Exception as exc:
                self._error = exc
        return invoke

    def _on_connect(self, rc, flags, props):
        if rc or flags:
            raise ConnectionError(f"CONNACK {rc}, flags {flags}")
        self._connected = True

    def _on_subscribe(self, mid, count, granted, props):
        if count != 1 or granted[0] != self._subscriptions.pop(mid):
            raise ConnectionError("subscription refused or QoS changed")

    def _on_publish(self, mid, reason, props):
        if reason >= 128:
            raise ConnectionError(f"publish refused {reason}")
        self._inflight.discard(mid)

    def _on_message(self, message, props):
        msg = message.contents
        expiry = U()
        found = self._lib.property_read_int32(props, MESSAGE_EXPIRY, c.byref(expiry), False)
        packet = Packet(msg.topic.decode(), c.string_at(msg.payload, msg.length),
                        msg.qos, msg.retain, expiry.value if found else None)
        # _wait() also runs callbacks, including during shutdown when there
        # will be no next poll. Transfer stops directly to the local queue.
        if self.role == EDGE and packet.name == "cmd/stop":
            self._on_stop(packet)
        else:
            self._incoming.append(packet)

    def _loop(self, timeout_ms):
        if not self._client:
            raise ConnectionError("closed")
        _check(self._lib.loop(self._client, timeout_ms, 1))
        if self._error:
            raise self._error

    def _wait(self, done):
        deadline = monotonic() + 4
        while not done():
            if monotonic() >= deadline:
                raise TimeoutError("MQTT response timeout")
            self._loop(10)

    def poll(self, timeout_ms=0):
        # Read a short burst in the same worker turn. Sleeping between echo,
        # neutral acknowledgement and the next tick can consume the input lease.
        for n in range(8):
            before = len(self._incoming), len(self._inflight)
            self._loop(0 if n else timeout_ms)
            if before == (len(self._incoming), len(self._inflight)):
                break
        incoming, self._incoming = self._incoming, []
        return incoming

    def publish(self, packet):
        if not self._client:
            raise ConnectionError("closed")
        packet.check(self.role)
        props = self._property(MESSAGE_EXPIRY, packet.expiry) if packet.expiry else P()
        mid = I()
        try:
            _check(self._lib.publish_v5(self._client, c.byref(mid), packet.topic.encode(),
                                        len(packet.payload), packet.payload,
                                        packet.qos, packet.retain, props))
            if packet.qos:
                self._inflight.add(mid.value)
        finally:
            self._lib.property_free_all(c.byref(props))

    def close(self, offline=None):
        """Graceful shutdown. For edge publish the matching offline packet first."""
        try:
            if self.role == EDGE:
                if offline != self._will:
                    raise ValueError("offline packet must match will")
                self.publish(offline)
            self._wait(lambda: not self._inflight)
            _check(self._lib.disconnect_v5(self._client, 0, None))
        finally:
            self.abort()

    def abort(self):
        if self._client:
            self._lib.destroy(self._client)
            self._client = None
            self._callbacks.clear()
            self._incoming.clear()
