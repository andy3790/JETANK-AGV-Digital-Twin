"""Offscreen control contract, without MQTT or a physical worker."""
import os, sys
os.environ["QT_QPA_PLATFORM"]="offscreen"
os.environ["JETANK_ROUTE_REPLAY"]="0"
os.environ["JETANK_TWIN"]="0"
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from agv_system.panel.window import Panel
from agv_system.phase12.session import Mission
from unittest.mock import Mock
from time import monotonic
import json
app=QApplication([])
w=Panel(1)
w.resize(800,480)
w.show()
d=w.destination
d.opened=True
d.load_floor()
w.tab(2)
w.activateWindow()
app.processEvents()
d.timer.stop()
bus=Mock()
bus.is_connected.return_value=True
bus.publish.return_value.rc=0
d.link=bus
d.focused=lambda:True
m=Mission("turnmock",monotonic(),True,pivot_only=True)
def state():
    s=m.report(monotonic())
    d.receive(bus,None,Mock(retain=False,payload=json.dumps(s).encode()))
    d.refresh()
    w.route_status()
    app.processEvents()
    assert w.size().toTuple()==(800,480)
def click():
    d.action.click()
    p=json.loads(bus.publish.call_args[0][1])
    m.command(p,monotonic())
    state()
state()
assert d.side.isVisible() and d.angle.isVisible() and not d.speed.isVisible()
for b in d.presets:
    b.click()
    assert d.angle.value()==int(b.text()[:-1])
d.side.setCurrentIndex(1)
click()
assert m.phase=="reserved" and m.spec["side"]=="RIGHT" and m.spec["degrees"]==180
assert not d.angle.isEnabled() and not d.side.isEnabled() and not d.accepting()
for b in [d.action,*d.presets]:
    assert b.fontMetrics().horizontalAdvance(b.text())<b.width(),b.text()
w.grab().save("phase12deploy/turn23b.png")
click()
assert m.phase=="driving"
m.local_stage=126;m.pwm=.44;state()
assert "126" in d.hint.text()
d.stop()
m.command(json.loads(bus.publish.call_args[0][1]),monotonic())
assert m.phase=="stopping"
m.returned(monotonic(),True,"cancel");state()
assert m.phase=="stopped"
m=Mission("road",monotonic(),True)
state()
assert not d.angle.isVisible() and d.speed.isVisible() and d.goal.isVisible() and d.speed.value()==75
print("UI OK",w.size(),d.caption.text())
# Touch a newly observed zone in an already approved automatic session.
# The mock link is the only command transport in this check.
from pathlib import Path
sample = Path("phase12deploy/scene1162.json")
if sample.exists():
    from agv_system.phase12.floor import distinct
    scene = dict(json.loads(sample.read_text()),revision=4000,stale=False)
    scene["zones"] = distinct(scene["zones"])
    d.map.render_scene(scene)
    d.seen = {z["key"] for z in scene["zones"]}
    assert len(d.map.scene["zones"])==len(d.seen)
    d.origin.setCurrentIndex(0)
    d.direction.setCurrentIndex(1)
    d.goal.setCurrentIndex(d.goal.findData("red"))
    w.route_status()
    app.processEvents()
    assert d.spec["pivot"]=="LEFT" and d.spec["direction"]=="cw"
    w.grab().save("phase12deploy/plan24.png")
    d.goal.setCurrentIndex(d.goal.findData("home"))
    click()
    click()
    assert m.phase=="driving" and d.map.selectable
    key,box = next((k,r) for k,r in d.map.hits if k=="red")
    w.grab().save("phase12deploy/live24.png")
    QTest.mouseClick(d.map,Qt.LeftButton,pos=box.center().toPoint())
    packet=json.loads(bus.publish.call_args[0][1])
    assert packet["op"]=="target" and packet["goal"]==key,packet
    m.command(packet,monotonic())
    assert m.target==key
    m.change="direct"
    state()
    assert d.mine() and not d.map.selectable and d.current_goal()==key
    assert w.size().toTuple()==(800,480),w.size()
    w.grab().save("phase12deploy/tap24.png")
    d.stop()
    m.stop("cancel",monotonic())
    m.returned(monotonic(),True,"cancel")
    state()
    print("TOUCH OK",key,len(d.map.polygons))
d.link=None
w.close()
