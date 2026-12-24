"""Offscreen route checks using only the isolated replay topic namespace."""
import argparse
import os
from time import monotonic

os.environ["JETANK_ROUTE_REPLAY"] = "1"
os.environ["QT_QPA_PLATFORM"] = "offscreen"

from PySide6.QtCore import QEventLoop, Qt, QTimer, QPoint
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QPushButton

from .window import Panel
from agv_system.phase12.mat import DOTS


def pause(ms):
    loop = QEventLoop()
    QTimer.singleShot(ms, loop.quit)
    loop.exec()


def check(mode):
    if mode == "proposal":
        os.environ.update(JETANK_TWIN="1",JETANK_TWIN_PORT="18094")
    app = QApplication([])
    w = Panel(1)
    w.resize(800, 480)
    w.show()
    w.activateWindow()
    pause(150)
    w.route_button.click()
    d = w.destination
    assert not d.live and d.prefix.endswith("/replay/")

    def wait(condition, limit=15):
        until = monotonic()+limit
        while monotonic() < until:
            pause(35)
            if condition():
                return
        raise AssertionError((d.data, d.hint.text(), d.caption.text(), d.focused()))

    try:
        pause(300)
        assert w.tabs.currentIndex() == 2
        d.manual.click()
        d.green.click()
        d.red.click()
        assert d.spec["green"] == "LEFT" and d.spec["red"] == "RIGHT"
        d.auto.click()
        for key in DOTS:
            d.goal.setCurrentIndex(d.goal.findData(key))
            assert d.spec["goal"] == key, key
        assert d.map.scene is None and not d.map.hits
        d.direction.setCurrentIndex(0)
        assert d.spec["direction"]=="cw"
        assert d.spec["path"][1]=="red"
        d.direction.setCurrentIndex(1)
        d.goal.setCurrentIndex(d.goal.findData("inner"))
        d.plus.click()
        assert d.speed.value() == 76
        d.minus.click()
        assert d.speed.value() == 75
        assert d.spec["goal"] == "inner" and d.spec["green"] == "LEFT"
        pause(100)
        print("LAYOUT", w.size(), d.size(), d.map.size(), flush=True)
        w.grab().save("phase12deploy/layout.png")
        assert w.size().toTuple() == (800, 480)
        for b in (w.route_button, w.ui.commandViewBtn, w.ui.midBtn, d.action, d.green, d.red):
            assert b.isVisible() and b.height() >= 38 and b.fontMetrics().horizontalAdvance(b.text()) < b.width()
        if mode == "layout":
            assert not d.action.isEnabled()

            def choose_blocks():
                dialog = QApplication.activeModalWidget()
                buttons = {b.text():b for b in dialog.findChildren(QPushButton)}
                buttons["녹색 → 보라"].click()
                dialog.grab().save("phase12deploy/blocked.png")
                buttons["적용 · 경로 재탐색"].click()
            d.goal.setCurrentIndex(d.goal.findData("blue"))
            QTimer.singleShot(160,choose_blocks)
            d.configure()
            assert d.spec["green"] == "LEFT"
            d.map.blocked.add("green-inner")
            d.replan()
            assert not d.spec and not d.action.isEnabled()
            d.map.blocked.clear()
            d.replan()
            assert d.spec["green"] == "STRAIGHT"
            import json
            from pathlib import Path
            sample = Path("phase12deploy/scene1162.json")
            if sample.is_file():
                data=json.loads(sample.read_text())
                d.map.render_scene(dict(data,revision=1,stale=False))
                pause(120)
                assert d.map.hits and not d.map.image.isNull()
                w.grab().save("phase12deploy/observed18.png")
                key,rect=d.map.hits[0]
                QTest.mouseClick(d.map,Qt.LeftButton,pos=rect.center().toPoint())
                assert d.spec["goal"]==key
            w.ui.commandViewBtn.click()
            assert w.tabs.currentIndex() == 0 and w.track_header.isVisible()
            return
        goal = "home" if mode in ("manual", "cancel", "focus", "proposal") else mode
        d.goal.setCurrentIndex(d.goal.findData(goal))
        if mode == "manual":
            d.manual.click()
            d.green.click()
        wait(lambda: d.action.isEnabled(), 50)
        assert d.data["phase"] == "ready"
        if mode == "proposal":
            print("WAIT PROPOSAL",flush=True)
            wait(lambda: d.proposed == "blue" and d.review.isVisible(),65)
            assert d.spec["goal"] == "home" and d.data["phase"] == "ready"
            pause(250)
            w.grab().save("phase12deploy/proposal.png")
            d.review.click()
            assert d.spec["goal"] == "blue" and d.data["phase"] == "ready"
            assert not d.pending and d.action.isEnabled()
        d.speed.setValue(90)
        d.action.click()
        wait(lambda: d.data.get("phase") == "reserved" and d.action.isEnabled())
        assert d.mine() and not d.goal.isEnabled()
        assert d.data["cruise"] == .90 and not d.speed.isEnabled()
        pause(300)
        assert d.data["phase"] == "reserved"
        w.grab().save("phase12deploy/confirmed.png")
        d.action.click()
        wait(lambda: d.data.get("phase") == "driving")
        pause(4100 if mode == "proposal" else 1050)
        w.grab().save("phase12deploy/tracking17.png")
        w.ui.commandViewBtn.click()
        assert w.tabs.currentIndex() == 2
        if mode == "cancel":
            w.ui.midBtn.click()
        if mode == "focus":
            w.hide()
        wait(lambda: d.data.get("phase") in ("arrived", "failed", "stopped"), 45)
        print("RESULT", d.data, flush=True)
        assert d.data["phase"] == ("stopped" if mode in ("focus", "cancel") else "arrived")
        assert d.data["zero"] and d.data["spec"] == d.spec
        w.grab().save("phase12deploy/result.png")
    finally:
        w.close()
        app.processEvents()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode")
    check(parser.parse_args().mode)
    print("PASS", flush=True)
