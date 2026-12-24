"""Frame and timing checks for one finite R12 run. No driver or camera I/O."""
from math import isfinite


class TrialWindow:
    """A rejected update ends the run. Never resume with the next frame."""

    def __init__(self):
        self.count = 0
        self.start = self.last_id = self.last_capture = self.last_time = None
        self.deadline = None
        self.closed = False

    def accept(self, frame, capture, left, right, now):
        if self.closed:
            return False
        self.closed = True
        values = (capture, left, right, now)
        if not (type(frame) is int and frame >= 3
                and all(type(x) in (int, float) and isfinite(x) for x in values)
                and 0 <= now - capture < .20 and min(left, right) >= 0
                and 0 < max(left, right) <= .30):
            return False
        if self.count:
            if not (frame == self.last_id + 1 and self.last_capture < capture
                    and self.last_time < now < self.deadline):
                return False
        else:
            self.start = now
        self.last_id, self.last_capture, self.last_time = frame, capture, now
        self.deadline = min(now + .18, capture + .20, self.start + 2.5)
        self.count += 1
        self.closed = False
        return True
