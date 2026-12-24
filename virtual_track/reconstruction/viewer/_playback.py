"""Seek a repeatable frame source without retaining decoded future images."""

from ._viewer import Viewer, finite


class ReplayController:
    """Pair a 1A iterator factory with a deterministic pose lookup."""

    def __init__(self, frame_factory, pose_for_frame, capture_times, *, viewer=None):
        self.viewer = viewer if viewer is not None else Viewer()
        self.capture_times = tuple(capture_times)
        self._frame_factory = frame_factory
        self._pose_for_frame = pose_for_frame
        self._frames = None
        self.reset()

    @property
    def frame_count(self):
        return len(self.capture_times)

    @property
    def next_delay_s(self):
        """Recorded time until the next frame, or a nominal 1/30 s when unknown."""
        if self.index >= self.frame_count - 1:
            return None
        if self.index < 0:
            return 0.0
        current, following = self.capture_times[self.index:self.index + 2]
        if finite(current) and finite(following) and following >= current:
            return float(following - current)
        return 1 / 30

    def reset(self):
        self.close()
        self.index = -1
        self.viewer.reset()

    def close(self):
        closer = getattr(self._frames, "close", None)
        if closer is not None:
            closer()
        self._frames = None

    def seek(self, index):
        """Render a zero-based replay index, or -1 for the initial empty screen."""
        if type(index) is not int or not -1 <= index < self.frame_count:
            raise ValueError("replay index out of range")
        if index < self.index:
            self.reset()
        if self.index < index and self._frames is None:
            if self.index != -1:
                raise RuntimeError("replay source was closed; reset before advancing")
            self._frames = iter(self._frame_factory())
        try:
            while self.index < index:
                frame = next(self._frames)
                self.viewer._consume(frame, self._pose_for_frame(frame))
                self.index += 1
        except StopIteration as exc:
            self.reset()
            raise ValueError("frame source ended before its declared length") from exc
        except Exception:
            self.reset()
            raise
        return self.viewer.render()

    def step(self, delta=1):
        """Move one replay frame forwards or backwards, bounded by the recording."""
        if type(delta) is not int or delta not in (-1, 1):
            raise ValueError("step must be -1 or 1")
        return self.seek(max(-1, min(self.frame_count - 1, self.index + delta)))
