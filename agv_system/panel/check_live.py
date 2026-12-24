"""Operator-invoked integration check for an isolated console and MotorDouble only."""
from argparse import ArgumentParser
from pathlib import Path
from time import monotonic

from PySide6.QtCore import QEventLoop, QTimer, Qt
from PySide6.QtGui import QFontInfo
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication
from .live import LivePanel
from agv_system.panel_preview.paint import font


def pause(ms):
    loop = QEventLoop()
    QTimer.singleShot(ms, loop.quit)
    loop.exec()


def check(w, output, observe=False, directions=None, road=True):
    if w.field:
        raise RuntimeError("automated input is forbidden on the physical panel")
    c = w.client
    writes = []
    def sample(d):
        pair = d.get("returned_pwm")
        if pair and any(pair):
            writes.append((d["state"]["state"], tuple(pair)))
    c.state.connect(sample)

    def wait(test, timeout=7):
        end = monotonic()+timeout
        while monotonic()<end:
            pause(15)
            if test():
                return
        raise AssertionError((w.name, w.intent, w.sent, w.m.hint, w.m.history[:4],
                              bool(c.frame), c.focused, bool(c.stop_id), w.floor.error,
                              {k:c.data.get(k) for k in ("armed","pending","owner","enabled","zero_confirmed")},
                              writes[-1:]))

    def center(key):
        wait(lambda: key in w.targets)
        return w.targets[key].center().toPoint()

    def tap(key):
        QTest.mouseClick(w, Qt.LeftButton, pos=center(key))
        pause(80)

    def shot(name):
        if output:
            w.grab().save(str(output/(name+".png")))

    def neutral():
        return w.name=="MANUAL_READY" and c.can_move() and c.data["armed"] and not w.intent

    def ready():
        if not neutral():
            if w.name=="STANDBY" and w.running:
                tap("manual")
            wait(neutral, 11)

    w.resize(800,480)
    w.show()
    w.activateWindow()
    wait(lambda: w.last_paint and w.snapshot and w.snapshot["frames"]>3, 16)
    family = QFontInfo(font(14,True)).family()
    print("UI", w.width(), w.height(), family, flush=True)
    if Path("fonts/usr/share/fonts/truetype/nanum/NanumGothic.ttf").is_file():
        assert family in ("NanumGothic","Noto Sans KR","Noto Sans CJK KR")
    first = w.snapshot["idx"]
    tap("inset")
    assert w.video_main
    shot("camera")
    tap("swap")
    wait(lambda: w.snapshot["idx"]>first)
    shot("manual")
    print("CAMERA", first, w.snapshot["idx"], "floor", w.snapshot["coverage"],
          "seen", sorted(w.m.seen), flush=True)
    if observe:
        return
    if w.m.maps.root.is_absolute() and not w.m.maps.file(1).exists():
        # The in-process test supplies an empty temporary directory.
        tap("library")
        tap("save:1")
        tap("load:1")
        if w.dialog=="position":
            tap("positioned")
        assert w.m.archived and w.m.position is None
        tap("library")
        tap("default")
        assert not w.m.archived and w.m.position is not None
        tap("records")
        tap("dismiss")
        wait(lambda: c.frame)
    assert w.name in {"STANDBY","LINK_LOST","MANUAL_READY","AUTO_READY","BLOCKED"}
    if not w.running or not c.data["owner"] or w.name in {"LINK_LOST","BLOCKED"}:
        tap("run")
    else:
        tap("manual")
    ready()
    print("READY", w.name, flush=True)
    for k, signs in (("forward",(1,1)),("back",(-1,-1)),("left",(-1,1)),("right",(1,-1))):
        if directions is not None and k not in directions:
            continue
        ready()
        tap("minus" if k in ("back","left") else "plus")
        ready()
        pt = center(k)
        start = w.snapshot["revision"]
        writes.clear()
        QTest.mousePress(w, Qt.LeftButton, pos=pt)
        try:
            wait(lambda: writes and w.snapshot["revision"]>start and w.name=="MANUAL_ACTIVE", 2.2)
            pause(250)
            if k=="forward":
                shot("held")
        finally:
            QTest.mouseRelease(w, Qt.LeftButton, pos=pt)
        assert writes and all(n=="MANUAL_ACTIVE" and 0<a*signs[0]==b*signs[1]<=w.m.pwm/100.
                              for n,(a,b) in writes), writes[:2]
        wait(lambda: c.data.get("zero_confirmed") and not c.held and w.name not in ("MANUAL_ACTIVE","STOPPING"))
        print("PAD", k, w.m.pwm, max((p for n,p in writes),key=lambda p:abs(p[0])),
              "map", start, w.snapshot["revision"], "ZERO", flush=True)
    if road:
        ready()
        tap("auto")
        wait(lambda: w.name=="AUTO_READY" and not w.intent and c.frame)
        shot("auto")
        writes.clear()
        tap("road")
        wait(lambda: w.name in ("AUTO_ACQUIRE","AUTO_ACTIVE","BLOCKED") or writes)
        pause(700)
        print("ROAD", w.name, writes[-1:], flush=True)
        tap("stop")
        wait(lambda: c.data.get("zero_confirmed") and not c.stop_id)
        tap("manual")
        ready()
    tap("run")
    wait(lambda: not c.data.get("owner") and not w.running and w.name=="STANDBY" and not w.intent)
    print("END", w.name, c.data["zero_confirmed"], "map", w.snapshot["revision"], flush=True)


if __name__ == "__main__":
    args = ArgumentParser()
    args.add_argument("--port", type=int, required=True)
    args.add_argument("--output", type=Path)
    args.add_argument("--motor-double", action="store_true")
    args.add_argument("--only", choices=["forward","back","left","right","road"])
    a = args.parse_args()
    app = QApplication([])
    panel = LivePanel(a.port)
    try:
        check(panel, a.output, not a.motor_double, [a.only] if a.only else None, a.only in (None,"road"))
    finally:
        if panel.data.get("owner"):
            panel.client.stop()
            pause(650)
        panel.shutdown()
