"""Apply delayed camera decisions in order, with the Jetson capture-age ceiling and motor lease."""
from collections import deque


class CommandTiming:
    def __init__(self):
        self.time = 0.
        self.pending = deque()
        self.pair = (0., 0.)
        self.deadline = 0.

    def submit(self, capture, delay, pair):
        arrival = max(capture + delay, self.pending[-1][0] if self.pending else self.time)
        self.pending.append((arrival, capture, tuple(pair)))

    def advance(self, end):
        intervals = []
        while self.time < end - 1e-10:
            while self.pending and self.pending[0][0] <= self.time + 1e-10:
                _, capture, pair = self.pending.popleft()
                if self.time - capture >= .20 or not any(pair):
                    self.pair = (0., 0.)
                    self.deadline = self.time
                else:
                    self.pair = pair
                    self.deadline = min(capture + .20, self.time + .18)
            if self.time >= self.deadline - 1e-10:
                self.pair = (0., 0.)
            event = self.pending[0][0] if self.pending else end
            if any(self.pair):
                event = min(event, self.deadline)
            tick = min(end, event)
            if tick > self.time:
                intervals.append((tick - self.time, self.pair))
            self.time = tick
        return intervals
