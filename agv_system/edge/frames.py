"""One camera writer, one control reader and independent latest-only observers."""

from dataclasses import dataclass, field
from threading import Lock

import numpy as np

from agv_system.control import Fault


@dataclass(frozen=True)
class Frame:
    boot_id: str
    frame_id: int
    capture_ms: int
    bgr: np.ndarray = field(repr=False, compare=False)
    pts_ns: int | None = None
    capture_mono_s: float | None = None

    def __post_init__(self):
        if (not isinstance(self.bgr, np.ndarray) or self.bgr.shape != (224, 224, 3)
                or self.bgr.dtype != np.uint8):
            raise ValueError("expected 224x224 BGR uint8")
        if self.capture_mono_s is not None and int(self.capture_mono_s * 1000) != self.capture_ms:
            raise ValueError("capture timestamps disagree")
        # A subscriber must not be able to edit inference input or a reused camera buffer.
        pixels = np.frombuffer(self.bgr.tobytes(), np.uint8).reshape(224, 224, 3)
        object.__setattr__(self, "bgr", pixels)


class FrameFeed:
    """The camera adapter only calls offer(). A slow consumer skips old frames."""

    def __init__(self):
        self._lock = Lock()
        self._claimed = False
        self._pending = None

    def offer(self, frame: Frame | Fault):
        if not isinstance(frame, (Frame, Fault)):
            raise TypeError("expected Frame or camera Fault")
        with self._lock:
            if not isinstance(self._pending, Fault):
                self._pending = frame

    def _claim(self):
        with self._lock:
            if self._claimed:
                raise RuntimeError("camera feed already owned")
            self._claimed = True

    def _take(self):
        with self._lock:
            item, self._pending = self._pending, None
            return item


class Subscription:
    """Poll from the video/area worker, never in the control loop."""

    def __init__(self, latest):
        self._latest = latest
        self._seen = -1

    def poll(self) -> Frame | None:
        frame = self._latest()
        if frame is not None and frame.frame_id > self._seen:
            self._seen = frame.frame_id
            return frame
        return None
