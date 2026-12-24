"""Offscreen 9B check on the Pi. Isolated 4B, 2B double, no broker or hardware."""
import os
from pathlib import Path
from queue import SimpleQueue
from tempfile import mkdtemp
from threading import Event
from time import monotonic
from unittest.mock import patch

import numpy as np
from PySide6.QtCore import QBuffer, QEventLoop, QIODevice, Qt, QTimer
from PySide6.QtGui import QImage
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from agv_system.console import Console, demo
from agv_system.console.http import LocalHTTP
from agv_system.console.runtime import HistoryWorker, start_worker
from agv_system.video.stream import FrameStamp, VideoFrame
from .window import Panel


def simulate(console, history, folder, shutdown, jpeg, paused, pad=False):
    boot, feed, cycles = demo.new_id(), demo.FrameFeed(), SimpleQueue()
    store = demo.DemoStorage(folder, boot, shutdown)
    worker = start_worker(store.run)
    report = store.boot.get(timeout=4)
    clock = lambda: console.clock() + 10_000

    def capture(number):
        if not paused.is_set():
            console.offer_video(VideoFrame(FrameStamp(boot, number, clock()), jpeg))
        return np.zeros((224, 224, 3), np.uint8)

    with demo.DriveService(boot, frames=feed, motor=demo.MotorDouble(), clock=clock,
                           records=cycles, policy_factory=lambda: demo.synthetic_policy,
                           mock_max_pwm=1. if pad else .35, mock_pad=pad) as drive, patch.object(demo, "synthetic_frame", capture):
        drive.start(locked=report.locked, checks_ok=report.checks_ok)
        edge = demo.AgvAdapter(demo.DrivePort(drive), now_ms=clock())
        demo._simulate(console, history, shutdown, None, store, edge, feed, cycles, clock, boot)
    worker.join(2)


def check(w, paused):
    c = w.client
    observed = set()
    c.state.connect(lambda d: observed.add(d["state"]["state"])
                    if d.get("returned_pwm") and any(d["returned_pwm"]) else None)

    def pause(ms):
        # Keep Qt and the Python workers running as in the real event loop.
        loop = QEventLoop()
        QTimer.singleShot(ms, loop.quit)
        loop.exec()

    def wait(predicate):
        deadline = monotonic() + 4
        while monotonic() < deadline:
            pause(10)
            if predicate():
                return
        raise AssertionError((w.state_name, w.hint.text(), w.message.text(), observed))

    def tap(button):
        wait(button.isEnabled)
        button.click()

    w.resize(800, 480)
    w.show()
    w.activateWindow()
    wait(lambda: w.reported)
    assert w.width() == 800 and w.height() == 480
    assert w.ui.startBtn.fontMetrics().inFont("한")
    assert w.ui.startBtn.text() == "제어권 받기" and w.mode.text() == "대기 중"
    paused.set()
    wait(lambda: w.preview.frozen)
    last = w.last_id
    assert not c.frame and not c.can_move() and not w.preview.token
    assert w.preview.image is not None and w.fps.text() == "재연결 중"
    pixels = w.preview.grab().toImage()
    x, y = pixels.width() // 2, pixels.height() // 2
    assert pixels.pixelColor(x, y).red() > 60
    assert pixels.pixelColor(x, y - min(x, y) + 15).red() < 60
    pause(140)
    assert w.last_id == last and w.preview.frozen and not c.frame
    paused.clear()
    wait(lambda: c.frame and w.last_id > last and not w.preview.frozen)
    print("PASS video stall, frozen image, overlay, fresh frame")
    tap(w.ui.startBtn)
    wait(lambda: c.data.get("enabled"))
    tap(w.run)
    wait(lambda: c.data.get("storage", {}).get("opened"))
    tap(w.auto)
    wait(lambda: w.state_name == "AUTO_READY")
    tap(w.action)
    wait(lambda: "AUTO_ACTIVE" in observed)
    tap(w.ui.midBtn)
    wait(lambda: c.stop_id is None and c.data.get("zero_confirmed"))
    tap(w.manual)
    wait(lambda: w.state_name == "MANUAL_READY")
    tap(w.action)
    wait(w.ui.goBtn.isEnabled)
    pause(450)
    wait(w.ui.goBtn.isEnabled)
    QTest.mousePress(w.ui.goBtn, Qt.LeftButton)
    wait(lambda: "MANUAL_ACTIVE" in observed)
    c.activate(False)
    QTest.mouseRelease(w.ui.goBtn, Qt.LeftButton)
    wait(lambda: c.stop_id is None and c.data.get("zero_confirmed"))
    assert c.held is None and not c.frame and not c.neutral
    assert w.preview.image is None
    c.activate(True)
    wait(lambda: w.state_name == "STANDBY" and c.focused and c.frame)
    tap(w.run)
    wait(lambda: c.data.get("current") and not c.data["state"]["run_id"])
    tap(w.ui.startBtn)
    wait(lambda: c.data.get("current") and not c.data["owner"])
    tap(w.ui.statusViewBtn)
    assert "모의 출력 0 확인" in w.ui.commandTable.toPlainText()
    print("PASS", w.size(), sorted(observed), "focus stop, end, history, release")


def main():
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    app = QApplication([])
    folder = Path(mkdtemp(prefix="check-9b-", dir="."))
    image = QImage(224, 224, QImage.Format_RGB32)
    image.fill(Qt.darkGray)
    buffer = QBuffer()
    buffer.open(QIODevice.WriteOnly)
    if not image.save(buffer, "JPEG"):
        raise RuntimeError("Qt JPEG unavailable")
    shutdown, paused, console = Event(), Event(), Console(max_pwm=.25)
    history = HistoryWorker(console, folder / "pi", shutdown, create=True)
    with LocalHTTP(console, 0) as http:
        workers = [start_worker(history.run), start_worker(http.serve_forever),
                   start_worker(simulate, console, history, folder / "edge", shutdown,
                                bytes(buffer.data()), paused)]
        w = Panel(http.server_port)
        try:
            check(w, paused)
        finally:
            w.close()
            app.processEvents()
            shutdown.set()
            http.shutdown()
            for worker in workers:
                worker.join(3)


if __name__ == "__main__":
    main()
