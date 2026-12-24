"""Offscreen Pi regression. No AGV link. Only a private localhost RTT probe."""
import json
import os
from pathlib import Path
from statistics import median
from time import monotonic
from unittest.mock import Mock
from uuid import uuid4

os.environ.update(QT_QPA_PLATFORM="offscreen",JETANK_ROUTE_REPLAY="0",JETANK_TWIN="0")
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import QEventLoop,QTimer,Signal,QObject,Qt
import paho.mqtt.client as mqtt
from .window import Panel
from . import assistant as ai
from agv_system.phase12.session import Mission


def pause(ms):
    loop = QEventLoop()
    QTimer.singleShot(ms,loop.quit)
    loop.exec()


class Receipt(QObject):
    received = Signal(bytes)


def check():
    app = QApplication([])
    w = Panel(1)
    w.resize(800,480)
    w.show()
    d = w.destination
    d.opened = True  # skip all vehicle/server setup
    d.link = Mock()
    d.link.is_connected.return_value = True
    d.data = Mission("dialog",monotonic(),True).report(monotonic())
    d.received = monotonic()
    d.seen = set(ai.PADS)
    d.result = ai.snapshot(dict(phase="arrived",reason="finish",live=True,zero=True,
                                destination="blue",change="direct",spec=dict(origin="green",goal="red")))
    w.tab(2)
    w.activateWindow()
    pause(120)
    assert w.size().toTuple()==(800,480) and w.ai.isVisible()
    assert w.ai.fontMetrics().horizontalAdvance(w.ai.text())<w.ai.width()
    w.grab().save("phase12deploy/advice-home.png")

    topic = "jetank/check/"+uuid4().hex
    ping = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2,clean_session=True)
    sink = Receipt()
    samples = {s:[] for s in ("before","during","after")}
    counts = dict.fromkeys(samples,0)
    stage = None

    def echo(raw):
        key,stamp = raw.decode().split()
        samples[key].append(1000*(monotonic()-float(stamp)))

    sink.received.connect(echo,Qt.QueuedConnection)
    ping.on_message = lambda _,__,msg:sink.received.emit(msg.payload)
    ping.connect("127.0.0.1",1883,15)
    ping.loop_start()
    pause(200)
    ping.subscribe(topic,qos=1)
    pause(200)

    def tick():
        d.received = monotonic()
        if stage:
            counts[stage]+=1
            ping.publish(topic,stage+" "+str(monotonic()),qos=1,retain=False)

    timer = QTimer()
    timer.timeout.connect(tick)
    timer.start(50)
    def resources(name):
        rss = next(line.split()[1] for line in Path("/proc/self/status").read_text().splitlines()
                   if line.startswith("VmRSS:"))
        available = next(line.split()[1] for line in Path("/proc/meminfo").read_text().splitlines()
                         if line.startswith("MemAvailable:"))
        print(name,"panel_kib",rss,"available_kib",available,flush=True)
    stage = "before"
    pause(3000)
    resources("before")
    stage = None
    w.ai.click()
    pause(100)
    a = w.advice
    assert a and a.isVisible() and a.record_line.isVisible()

    def query(button):
        nonlocal stage
        stage = "during"
        button.click()
        assert a.proc and not a.apply.isEnabled()
        while a.proc:
            pause(40)
        stage = None
        print(a.status.text(),a.metrics,a.answer.toPlainText()[:160],flush=True)
        assert a.metrics and not d.link.publish.called
        pause(100)

    query(a.summary)
    assert "파랑 구역 도착" in a.answer.toPlainText()
    a.grab().save("phase12deploy/advice-result.png")
    a.record = dict(d.result,reason="link",phase="stopped")
    query(a.error)
    assert "무선" in a.answer.toPlainText()
    a.record = d.result
    a.prompt.setText("AGV는 무엇인가요? 한 문장으로 답해줘.")
    query(a.ask)
    a.prompt.setText("빨강 말고 파란색")
    a.propose.click()
    assert not a.proc and not a.apply.isEnabled()
    a.prompt.setText("파란색 작업 구역으로 가고 싶어")
    original = d.goal.currentData()
    query(a.propose)
    assert a.selection and a.apply.isEnabled() and d.goal.currentData()==original
    a.grab().save("phase12deploy/advice-goal.png")
    context,key,route = a.selection
    d.seen.remove(key)
    assert not d.select_suggestion(context,key,route)
    d.seen.add(key)
    d.data["session"] = "other"
    assert not d.select_suggestion(context,key,route)
    d.data["session"] = context[0]
    a.apply.click()
    pause(160)
    assert not w.advice and d.goal.currentData()=="blue" and d.auto.isChecked()
    assert not d.link.publish.called and not d.pending
    stage = "after"
    pause(3000)
    resources("after")
    stage = None
    pause(150)
    timer.stop()
    ping.disconnect()
    ping.loop_stop()
    for key,seq in samples.items():
        seq.sort()
        assert len(seq)>30
        print(key,len(seq),counts[key],"median/p95/max ms",*[round(v,2) for v in
              (median(seq),seq[int(len(seq)*.95)],seq[-1])],flush=True)

    for phase in ("reserved","driving","stopping","verifying"):
        d.data["phase"]=phase
        w.route_status()
        w.ai.click()
        assert not w.advice and not w.ai.isEnabled()
    d.data["phase"]="ready"
    w.route_status()
    os.environ["LLAMA_MODEL_PATH"] = "/no/such/local/weights.gguf"
    w.ai.click()
    pause(80)
    a = w.advice
    a.summary.click()
    while a.proc:
        pause(50)
    assert not a.metrics and "출력 0 확인" in a.answer.toPlainText()
    a.reject()
    os.environ.pop("LLAMA_MODEL_PATH")
    w.ai.click()
    w.advice.summary.click()
    pause(300)
    w.advice.cancel.click()
    assert not w.advice.proc and not w.advice.apply.isEnabled()
    w.advice.reject()
    assert not d.link.publish.called
    print("OK: selection only, no vehicle messages, stale/blocked/busy guards, model missing and cancel")
    w.close()


if __name__=="__main__":
    check()
