"""Robot-free Qt test utilities shared by the Phase 10 checks."""
from time import monotonic

from PySide6.QtCore import QEventLoop, QTimer

from agv_system.panel.window import Panel


def ms():
    return int(monotonic() * 1000)


def pause(duration):
    loop = QEventLoop()
    QTimer.singleShot(duration, loop.quit)
    loop.exec()


class View:
    def __init__(self, port):
        self.w = Panel(port)
        self.c = self.w.client
        self.count = 0
        self.states = []
        self.outputs = set()
        self.frames = set()
        self.offline = 0
        self.on_poll = None
        self.c.state.connect(self.capture)
        self.w.resize(800, 480)
        self.w.show()
        self.w.activateWindow()

    def capture(self, d):
        if not d.get("current"):
            self.offline += 1
            return
        name = d["state"]["state"]
        self.count += 1
        if name not in self.states[-1:]:
            self.states.append(name)
        if d.get("video_id") is not None:
            self.frames.add(d["video_id"])
        if any(d.get("returned_pwm") or ()):
            self.outputs.add(name)

    @property
    def data(self):
        return self.c.data

    @property
    def state(self):
        return self.data.get("state") or {}

    @property
    def storage(self):
        return self.data.get("storage", {})

    @property
    def zero(self):
        return self.data.get("current") and self.data.get("zero_confirmed") and not self.c.stop_id

    def wait(self, predicate, label, seconds=5):
        until = monotonic() + seconds
        while monotonic() < until:
            pause(12)
            if self.on_poll:
                self.on_poll()
            if predicate():
                return ms()
        raise RuntimeError(label + " / " + str(self.w.state_name))

    def tap(self, button, label):
        self.wait(button.isEnabled, label)
        t = ms()
        button.click()
        return t

    def delay(self, duration):
        until = ms() + duration
        self.wait(lambda: ms() >= until, "sampling interval")

    def close(self):
        self.w.close()
        pause(100)
