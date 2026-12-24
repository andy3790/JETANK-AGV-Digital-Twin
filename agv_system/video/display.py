"""Presentation feedback for one screen, on the screen owner's event loop."""

from collections import OrderedDict
from dataclasses import dataclass

from agv_system.edge import monotonic_ms

from .stream import FrameStamp, VideoFrame


DISPLAY_FRESH_MS = 300
MAX_PENDING = 8


@dataclass(frozen=True)
class DisplayReport:
    stamp: FrameStamp
    received_ms: int
    displayed_ms: int


class DisplayTracker:
    """Track a bounded set of screen-local frames awaiting presentation."""

    def __init__(self, boot_id, *, clock=monotonic_ms):
        self._boot_id = boot_id
        self._clock = clock
        self._received = self._displayed = None
        self._pending: OrderedDict[int, tuple[VideoFrame, int]] = OrderedDict()

    @property
    def received(self):
        return self._received

    @property
    def displayed(self):
        return self._displayed

    @property
    def pending_count(self):
        self._expire_pending(self._clock())
        return len(self._pending)

    def _expire_pending(self, now):
        while self._pending:
            _, received_ms = next(iter(self._pending.values()))
            if now - received_ms < DISPLAY_FRESH_MS:
                break
            self._pending.popitem(last=False)

    def receive(self, frame: VideoFrame):
        """Register a frame for this screen without advancing displayed."""
        now = self._clock()
        self._expire_pending(now)
        stamp = frame.stamp
        if stamp.boot_id != self._boot_id or (self._received is not None and (
                stamp.frame_id <= self._received.frame_id
                or stamp.capture_ms <= self._received.capture_ms)):
            return False
        if len(self._pending) == MAX_PENDING:
            self._pending.popitem(last=False)
        self._pending[stamp.frame_id] = (frame, now)
        self._received = stamp
        return True

    def mark_displayed(self, frame: VideoFrame):
        """Confirm an exact registered object and retire any older candidates."""
        now = self._clock()
        self._expire_pending(now)
        fid = frame.stamp.frame_id
        entry = self._pending.get(fid)
        if entry is None or entry[0] is not frame or now < entry[1]:
            return None
        self._displayed = DisplayReport(frame.stamp, entry[1], now)
        while self._pending and next(iter(self._pending)) <= fid:
            self._pending.popitem(last=False)
        return self._displayed

    def view_frame_id(self, boot_id):
        """Return a recent presented ID, or None to inhibit video-dependent input."""
        now = self._clock()
        self._expire_pending(now)
        report = self._displayed
        if (report is not None and report.stamp.boot_id == boot_id
                and 0 <= now - report.received_ms < DISPLAY_FRESH_MS):
            return report.stamp.frame_id
        return None
