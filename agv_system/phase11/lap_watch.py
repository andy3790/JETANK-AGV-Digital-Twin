"""Host-side feedback relay. Carries only observation freshness or terminal events."""
import os
from pathlib import Path
import select
import sys
import time


class Feedback:
    """Drain all complete messages in each OS read, including a trailing stop."""
    def __init__(self):
        self.partial = b""
        self.last = 0.
        self.closed = False

    def read(self, data, tick):
        if self.closed:
            raise ValueError("already finished")
        lines = (self.partial + data).split(b"\n")
        self.partial = lines.pop()
        if len(self.partial) > 128:
            raise ValueError("bad feedback")
        result = None
        for line in lines:
            token, status = line.decode("ascii").split()
            stamp = float(token)
            if not self.last < stamp <= tick:
                raise ValueError("invalid clock")
            self.last = stamp
            result = stamp, status
            if status not in ("wait", "seen"):
                self.closed = True
                break
        return result


def watch(path):
    # This file is read only by the trial with the matching fresh run name.
    tmp = path.with_suffix(".new")
    def write(issued, status):
        tmp.write_text("{} {}".format(issued, status))
        os.replace(str(tmp), str(path))
    if path.exists():
        raise RuntimeError("each observation session needs a new name")
    end = time.monotonic() + 240
    receiver = Feedback()
    tick = 0.
    next_tick = 0.
    terminal = False
    try:
        while time.monotonic() < end:
            now = time.monotonic()
            if now >= next_tick:
                tick = now
                print(tick, flush=True)
                next_tick = now + .08
            if not select.select([sys.stdin], [], [], max(0., next_tick-time.monotonic()))[0]:
                continue
            data = os.read(sys.stdin.fileno(), 4096)
            if not data:
                break
            update = receiver.read(data, tick)
            if update:
                write(*update)
            if receiver.closed:
                terminal = True
                return
    finally:
        if not terminal:
            write(0., "closed")

if __name__ == "__main__":
    if not sys.argv[1].isalnum():
        raise ValueError("trial")
    watch(Path(sys.argv[1]+".watch"))
