"""Ordered checkpoints, independent of the OpenCV capture backend."""
from math import hypot


class Lap:
    """Counterclockwise start at yellow, two side branches, then the start line."""
    gates = (
        ("upper_right_exit", lambda x, y: x >= 725 and y < 157),
        ("orange", lambda x, y: 410 <= x <= 680 and y < 153),
        ("green", lambda x, y: x < 406 and 115 <= y < 233),
        ("left_branch", lambda x, y: x < 423 and 235 <= y <= 347),
        ("purple_exit", lambda x, y: x < 380 and 376 <= y <= 510),
        ("blue", lambda x, y: 325 <= x <= 505 and y > 490),
        ("red", lambda x, y: 670 <= x <= 839 and y > 495),
        ("right_branch", lambda x, y: x > 840 and y > 395),
    )

    def __init__(self):
        self.origin = None
        self.previous = None
        self.history = []
        self.final = None
        self.last_good = None
        self.still = None
        self.streak = 0
        self.reached_left = self.reached_bottom = False

    def observe(self, now, point):
        if self.final:
            return self.final
        if point is None:
            self.streak = 0
            if self.origin and now - self.last_good > .60:
                self.final = "lost"
            return self.final or "wait"
        x, y = point
        if self.origin is None:
            if not (837 <= x <= 1018 and 223 <= y <= 355):
                return "wait"
            self.origin = point
        if (not 130 <= x <= 1055 or (431 <= x <= 743 and 175 < y < 458)
                or (y > 195 and y < 415 and not (x < 435 or x > 737))):
            self.final = "off_course"
            return self.final
        self.previous, self.last_good = point, now
        self.reached_left |= x < 405
        self.reached_bottom |= self.reached_left and y > 470 and x > 560
        moved = hypot(x-self.origin[0], y-self.origin[1]) > 18
        if self.still or moved:
            if not self.still or hypot(x-self.still[0], y-self.still[1]) > 12:
                self.still = (x, y, now)
            elif now-self.still[2] > 4.0:
                self.final = "stalled"
                return self.final
        step = len(self.history)
        if step < len(self.gates):
            label, inside = self.gates[step]
            self.streak = self.streak+1 if inside(x, y) else 0
            if self.streak >= 2:
                self.history.append((label, now, x, y))
                self.streak = 0
        elif x >= 810 and y <= self.origin[1] and abs(x-self.origin[0]) <= 100:
            self.history.append(("finish", now, x, y))
            self.final = "finish"
        elif y < self.origin[1]-60:
            self.final = "missed_finish"
        if self.reached_bottom and x > 790 and y <= self.origin[1] and not self.final:
            self.final = "missed_gate"
        return self.final or "seen"
