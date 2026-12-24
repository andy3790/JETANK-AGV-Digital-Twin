"""Bounded TCP JPEG pull, independent of 2B's control loop."""

from dataclasses import asdict, dataclass, field, replace
from io import BytesIO
from ipaddress import IPv4Address
import json
from socket import (AF_INET, SOCK_STREAM, IPPROTO_TCP, TCP_NODELAY, SOL_SOCKET, SO_REUSEADDR,
                    socket, timeout as SocketTimeout)
from struct import Struct
from threading import Event, Thread
from time import monotonic

from agv_system.edge import monotonic_ms


JPEG_LIMIT = 128 * 1024
METADATA_LIMIT = 512
REQUEST = b"\x01"
SUBSCRIBE = b"\x02"
SIZES = Struct("!HI")
MIN_ENCODE_INTERVAL = .040
MAX_SEND_AGE_MS = 200
SEND_TIMEOUT = .150
RECEIVE_TIMEOUT = .250
PANEL_INTERVAL = .065


def _uint(value):
    return type(value) is int and 0 <= value < 2**64


@dataclass(frozen=True)
class FrameStamp:
    boot_id: str
    frame_id: int
    capture_ms: int
    pts_ns: int | None = None
    capture_mono_s: float | None = None

    def __post_init__(self):
        if (not isinstance(self.boot_id, str) or not 1 <= len(self.boot_id.encode("utf8")) <= 64
                or not _uint(self.frame_id) or not _uint(self.capture_ms)
                or (self.pts_ns is not None and not _uint(self.pts_ns))):
            raise ValueError("invalid video frame identity")
        t = self.capture_mono_s
        if t is not None and (type(t) not in (int, float) or not 0 <= t < 2**64 / 1000
                              or int(t * 1000) != self.capture_ms):
            raise ValueError("invalid video capture time")


@dataclass(frozen=True)
class VideoFrame:
    stamp: FrameStamp
    jpeg: bytes = field(repr=False)

    def __post_init__(self):
        if not 0 < len(self.jpeg) <= JPEG_LIMIT:
            raise ValueError("invalid JPEG size")

    def decode_rgb(self):
        """Return a 224×224 Pillow RGB image after checking dimensions."""
        from PIL import Image

        with Image.open(BytesIO(self.jpeg), formats=("JPEG",)) as image:
            if image.size != (224, 224):
                raise ValueError("invalid JPEG dimensions")
            return image.convert("RGB")


@dataclass(frozen=True)
class PublisherStats:
    polled: int = 0
    sent: int = 0
    stale: int = 0
    encode_rejected: int = 0
    socket_failures: int = 0
    jpeg_bytes: int = 0
    max_in_flight: int = 0


class VideoPublisher:
    """One worker, one active pull, one encoded response at a time."""

    def __init__(self, subscription, address=("127.0.0.1", 0), *, clock=monotonic_ms, peer=None):
        host, port = address
        self._address = (str(IPv4Address(host)), port)
        self._peer = str(IPv4Address(peer)) if peer is not None else None
        self._clock = clock
        self._subscription = subscription
        self._stats = PublisherStats()
        self._next_encode = 0.
        self._stop = Event()
        self._listener = self._thread = None
        self._error = None

    @property
    def address(self):
        return self._listener.getsockname()

    @property
    def stats(self):
        return self._stats

    def __enter__(self):
        import cv2

        if self._listener is not None:
            raise RuntimeError("publisher already started")
        self._listener = socket(AF_INET, SOCK_STREAM)
        try:
            if self._peer is not None:
                self._listener.setsockopt(SOL_SOCKET, SO_REUSEADDR, 1)
            self._listener.bind(self._address)
            self._listener.listen(1)
            self._listener.settimeout(.050)
        except OSError:
            self._listener.close()
            raise
        self._thread = Thread(target=self._serve, args=(cv2,), name="video-publisher", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()
        self._listener.close()
        if self._error is not None and exc[0] is None:
            raise RuntimeError("video worker failed") from self._error

    def _count(self, **increments):
        self._stats = replace(self._stats, **{
            key: getattr(self._stats, key) + amount for key, amount in increments.items()
        })

    def _serve(self, cv2):
        try:
            while not self._stop.is_set():
                try:
                    conn, remote = self._listener.accept()
                except (SocketTimeout, TimeoutError):
                    continue
                with conn:
                    if self._peer is not None and remote[0] != self._peer:
                        continue
                    conn.settimeout(SEND_TIMEOUT)
                    try:
                        command = conn.recv(1)
                        if command == REQUEST:
                            self._respond(conn, cv2)
                        elif command == SUBSCRIBE and self._peer is not None:
                            # Keep two credits in flight on the dedicated Qt connection.
                            # Each additional frame requires one client acknowledgement.
                            conn.setsockopt(IPPROTO_TCP, TCP_NODELAY, 1)
                            for i in range(2):
                                self._respond(conn, cv2)
                                self._stop.wait(PANEL_INTERVAL)
                            conn.settimeout(RECEIVE_TIMEOUT)
                            while not self._stop.is_set() and conn.recv(1) == REQUEST:
                                self._respond(conn, cv2)
                                self._stop.wait(PANEL_INTERVAL)
                    except OSError:
                        self._count(socket_failures=1)
        except Exception as exc:
            self._error = exc

    def _encode(self, cv2):
        now = monotonic()
        if now < self._next_encode:
            return None
        frame = self._subscription.poll()
        if frame is None:
            return None
        self._next_encode = now + MIN_ENCODE_INTERVAL
        self._count(polled=1)
        if not 0 <= self._clock() - frame.capture_ms < MAX_SEND_AGE_MS:
            self._count(stale=1)
            return None
        self._stats = replace(self._stats, max_in_flight=1)
        try:
            stamp = FrameStamp(frame.boot_id, frame.frame_id, frame.capture_ms,
                               frame.pts_ns, frame.capture_mono_s)
            meta = json.dumps(asdict(stamp), separators=(",", ":"), ensure_ascii=False).encode("utf8")
            quality = 50 if self._peer is not None else 75
            ok, jpeg = cv2.imencode(".jpg", frame.bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
        except (ValueError, cv2.error):
            self._count(encode_rejected=1)
            return None
        if not ok or jpeg.nbytes > JPEG_LIMIT or jpeg.nbytes == 0 or len(meta) > METADATA_LIMIT:
            self._count(encode_rejected=1)
            return None
        if not 0 <= self._clock() - stamp.capture_ms < MAX_SEND_AGE_MS:
            self._count(stale=1)
            return None
        return meta, jpeg

    def _respond(self, conn, cv2):
        encoded = self._encode(cv2)
        if encoded is None:
            conn.sendall(SIZES.pack(0, 0))
            return
        meta, jpeg = encoded
        conn.sendall(SIZES.pack(len(meta), jpeg.nbytes) + meta + jpeg.tobytes())
        self._count(sent=1, jpeg_bytes=jpeg.nbytes)


def _read_exact(conn, size, deadline):
    data = bytearray(size)
    pending = memoryview(data)
    while pending:
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise TimeoutError("video response deadline")
        conn.settimeout(remaining)
        n = conn.recv_into(pending)
        if not n:
            raise EOFError("truncated video response")
        pending = pending[n:]
    return bytes(data)


class VideoReceiver:
    """Pull one frame on a worker. None means the publisher has no fresh frame."""

    def __init__(self, address):
        host, port = address
        self._address = (str(IPv4Address(host)), port)

    def pull(self):
        deadline = monotonic() + RECEIVE_TIMEOUT
        with socket(AF_INET, SOCK_STREAM) as conn:
            conn.settimeout(RECEIVE_TIMEOUT)
            conn.connect(self._address)
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise TimeoutError("video connection deadline")
            conn.settimeout(remaining)
            conn.sendall(REQUEST)
            return _receive(conn, deadline)


def _receive(conn, deadline):
    meta_size, jpeg_size = SIZES.unpack(_read_exact(conn, SIZES.size, deadline))
    if (meta_size, jpeg_size) == (0, 0):
        return None
    if not (0 < meta_size <= METADATA_LIMIT and 0 < jpeg_size <= JPEG_LIMIT):
        raise ValueError("video response exceeds size limits")
    raw = _read_exact(conn, meta_size, deadline)
    try:
        stamp = FrameStamp(**json.loads(raw.decode("utf8")))
    except (TypeError, ValueError, RecursionError) as exc:
        raise ValueError("invalid video metadata") from exc
    return VideoFrame(stamp, _read_exact(conn, jpeg_size, deadline))


class CameraStream(VideoReceiver):
    """A single RPi viewer. Expire each credit, including time spent queued."""
    def __init__(self, address):
        super().__init__(address)
        self.conn = None

    def close(self):
        if self.conn is not None:
            self.conn.close()
            self.conn = None

    def pull(self):
        try:
            if self.conn is None:
                self.conn = socket(AF_INET, SOCK_STREAM)
                self.conn.settimeout(RECEIVE_TIMEOUT)
                self.conn.setsockopt(IPPROTO_TCP, TCP_NODELAY, 1)
                self.conn.connect(self._address)
                self.deadlines = [monotonic() + RECEIVE_TIMEOUT] * 2
                self.conn.sendall(SUBSCRIBE)
            frame = _receive(self.conn, self.deadlines.pop(0))
            self.deadlines.append(monotonic() + RECEIVE_TIMEOUT)
            self.conn.sendall(REQUEST)
            return frame
        except (OSError, EOFError, ValueError):
            self.close()
            raise
