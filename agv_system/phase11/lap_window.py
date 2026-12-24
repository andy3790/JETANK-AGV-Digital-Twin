"""Local admission checks for one supervised R12 circuit."""
from math import isfinite


def valid_cruise(pwm):
    """Hundredths of normalized forward drive, including full scale."""
    return (type(pwm) in (int, float) and .40 <= pwm <= 1.
            and round(pwm, 2) == pwm)


def inner_reverse_limit(forward):
    return round(min(.18, .45 * max(0., round(forward, 6))), 6)


def supervisor(text, now):
    fields = text.split()
    if len(fields) != 2:
        return "watch_missing"
    stamp, state = fields
    if state != "seen":
        return state
    if not 0 <= now - float(stamp) < 1.25:
        return "watch_timeout"
    return "seen"


class LapWindow:
    """Single run only, bounded by the original worker leases and an upper timeout."""

    def __init__(self, cruise=.40):
        if not valid_cruise(cruise):
            raise ValueError("invalid field cruise")
        self.cruise = cruise
        self.count = 0
        self.start = self.frame = self.last_capture = self.last_time = None
        self.deadline = None
        self.closed = False

    def accept(self, frame, capture, left, right, now):
        if self.closed:
            return False
        self.closed = True
        if not (type(frame) is int and frame >= 3
                and all(type(x) in (int, float) and isfinite(x)
                        for x in (capture, left, right, now))
                and 0 <= now - capture < .20 and 0 < max(left, right) <= self.cruise
                and min(left, right) >= -inner_reverse_limit(max(left, right))):
            return False
        if self.count:
            if not (frame == self.frame + 1 and self.last_capture < capture
                    and self.last_time < now < self.deadline):
                return False
        else:
            self.start = now
        self.last_time, self.frame, self.last_capture = now, frame, capture
        self.deadline = min(now + .18, capture + .20, self.start + 85.)
        self.count += 1
        self.closed = False
        return True
