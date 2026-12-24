"""Direction, observed ground and one-shot destination control."""
import json
import os
from pathlib import Path
from time import monotonic
from uuid import uuid4

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import QWidget, QLabel, QPushButton, QHBoxLayout, QVBoxLayout, QComboBox, QSlider

from PySide6.QtWidgets import QGridLayout, QDialog, QSpinBox

from agv_system.phase12.bridge import Offers, restrictions, serve, OBS
from .mat_view import CourseMap
from . import assistant
from agv_system.phase12.mat import ROADS, LABELS, valid_pose
from agv_system.phase12.observer import Observer
from agv_system.phase11.lap_window import valid_cruise
from agv_system.phase12.course import plan, checked, STOPS, TURN, CLOCKWISE
from agv_system.phase12.session import PREFIX, ACTIVE, FINAL
from agv_system.phase12.turn import PWM, specification, checked_turn, estimate_seconds
from agv_system.phase12.fastest import fastest, PADS

PHASES = dict(waiting="출발점 확인 중", ready="경로 선택", reserved="경로 수신 완료",
              driving="목적지 주행 중", stopping="정지 확인 중", verifying="정지 상태 확인 중",
              arrived="도착 확인", stopped="주행 취소", failed="확인 필요")
REASONS = dict(link="화면 연결 만료", lost="상단 추적 끊김", missed="정차 지점 통과",
               wrong_branch="분기 경로 불일치", origin="출발점 이탈", rest="정차 위치 미확인",
               expired="시간 만료", worker="구동기 종료 확인 필요", zero="출력 0 미확인",
               cancel="사용자 정지", off_course="코스 이탈", stalled="이동 정체",
               stale="상단 위치 만료", end="재생 종료", missed_gate="경유지 누락",
               missed_finish="복귀선 누락")
REASONS.update(speed_changed="예약 속도 불일치", input_timeout="주행 입력 만료",
               no_path_or_end="주행선 소실", gate="구동 조건 만료")
REASONS.update(turn_lost="회전 기준 소실", turn_direction="회전 방향 또는 각도 이상",
               turn_stalled="회전 진행 확인 실패",handoff="회전 후 주행 입력 확인 실패")


class Destination(QWidget):
    event = Signal(str)

    def __init__(self):
        super().__init__()
        self.map = CourseMap()
        self.observer = None
        self.seen = set()
        self.saved = Path("phase12deploy/last-floor.json")
        self.saved_id = None
        self.direction = QComboBox()
        self.direction.addItem("시계 ↻","cw")
        self.direction.addItem("반시계 ↺","ccw")
        self.direction.setMinimumWidth(106)
        self.direction.setStyleSheet("QComboBox{min-height:37px;border:1px solid #bccce1;border-radius:7px;padding-left:7px}")
        self.direction.setCurrentIndex(1)
        self.direction.setToolTip("현재 차량이 향한 방향")
        self.origin = QComboBox()
        for k in PADS:
            self.origin.addItem("출발 "+LABELS[k],k)
        self.origin.setStyleSheet(self.direction.styleSheet())
        self.sending = self.asked = None
        self.blocks = {"ccw":set(),"cw":set()}
        self.map.manage.connect(self.configure)
        self.inbox, self.server, self.proposed = Offers(), None, None
        self.review = QPushButton()
        self.review.setObjectName("primary")
        self.review.clicked.connect(self.accept_goal)
        self.review.hide()
        self.dismiss = QPushButton("거절")
        self.dismiss.hide()
        self.dismiss.clicked.connect(self.decline)
        self.preview_only = False
        self.allowed = []
        self.live = os.getenv("JETANK_ROUTE_REPLAY") != "1"
        self.result = assistant.load_last() if self.live else None
        self.origin.setVisible(self.live)
        self.prefix = PREFIX + ("live/" if self.live else "replay/")
        self.title = "실차" if self.live else "기록 재생"
        self.owner = uuid4().hex
        self.link = self.latest = self.spec = None
        self.data = {}
        self.received = self.pending = 0.
        self.cancelling = False
        self.opened = False
        self.last_phase = None
        self.location = "위치 대기"
        self.speed = QSlider(Qt.Horizontal)
        self.speed.setRange(40, 100)
        self.speed.setValue(75)
        self.speed.setSingleStep(1)
        self.speed.setPageStep(5)
        self.speed.setAccessibleName("순항 PWM")
        self.speed.setStyleSheet("QSlider{min-height:36px} QSlider::groove:horizontal{height:7px;"
                                 "border-radius:3px;background:#d7e1ef} QSlider::sub-page:horizontal{"
                                 "background:#2460c9;border-radius:3px} QSlider::handle:horizontal{"
                                 "width:23px;margin:-9px 0;background:#174b9b;border-radius:11px}")
        self.value = QLabel("PWM  0.75")
        self.value.setObjectName("number")
        self.value.setMinimumWidth(90)
        self.speed.valueChanged.connect(lambda v: self.value.setText("PWM  %.2f" % (v/100.)))
        self.minus, self.plus = QPushButton("−"), QPushButton("+")
        for button, delta in ((self.minus,-1), (self.plus,1)):
            button.setFixedWidth(42)
            button.setAutoRepeat(True)
            button.clicked.connect(lambda _, d=delta: self.speed.setValue(self.speed.value()+d))
        self.caption = QLabel("목적지 주행")
        self.caption.setObjectName("mode")
        self.status = QLabel("현장 준비 대기")
        self.status.setObjectName("output")
        self.hint = QLabel()
        self.hint.setObjectName("hint")
        self.goal = QComboBox()
        self.moving_goal = QLabel()
        self.moving_goal.setStyleSheet("background:#e6f0ff;color:#124998;font-weight:bold;"
                                       "padding:0 9px;border-radius:6px;min-height:37px")
        self.moving_goal.hide()
        self.goal.setStyleSheet("QComboBox{min-height:37px;border:1px solid #bccce1;"
                                "border-radius:7px;padding-left:10px;font-weight:bold}"
                                "QAbstractItemView::item {min-height:34px;}")
        for k, v in STOPS.items():
            self.goal.addItem("탐색 · 노랑 복귀" if k=="home" else v[0], k)
            if self.live and k!="home":
                self.goal.view().setRowHidden(self.goal.count()-1,True)
        self.goal.setCurrentIndex(self.goal.findData("home"))
        self.auto = QPushButton("자동 · 최단 시간")
        self.manual = QPushButton("분기 직접 선택")
        self.green = QPushButton()
        self.red = QPushButton()
        self.action = QPushButton()
        self.action.setObjectName("primary")
        self.side = QComboBox()
        self.side.addItem("왼쪽 ↺","LEFT")
        self.side.addItem("오른쪽 ↻","RIGHT")
        self.side.setStyleSheet(self.direction.styleSheet())
        self.angle = QSpinBox()
        self.angle.setRange(15,180)
        self.angle.setSuffix("°")
        self.angle.setValue(180)
        self.angle.setStyleSheet("QSpinBox{min-height:42px;font-size:21px;padding-right:40px}"
                                "QSpinBox::up-button,QSpinBox::down-button{width:38px}")
        self.presets = []
        for deg in (45,90,180):
            button = QPushButton(str(deg)+"°")
            button.clicked.connect(lambda _, a=deg:self.angle.setValue(a))
            self.presets.append(button)
        self.pivot_widgets = (self.side,self.angle,*self.presets)
        self.road_speed = None
        for w in self.pivot_widgets:
            w.hide()
        self.angle.valueChanged.connect(self.display)
        self.side.currentIndexChanged.connect(self.display)
        for b in (self.auto, self.manual, self.green, self.red):
            b.setCheckable(True)
        self.auto.clicked.connect(lambda: self.mode(False))
        self.manual.clicked.connect(lambda: self.mode(True))
        self.green.clicked.connect(self.replan)
        self.red.clicked.connect(self.replan)
        self.goal.currentIndexChanged.connect(self.changed)
        self.direction.currentIndexChanged.connect(self.change_direction)
        self.map.picked.connect(self.pick)
        self.origin.currentIndexChanged.connect(self.changed)
        self.speed.valueChanged.connect(self.replan)
        self.action.clicked.connect(self.proceed)
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(4)
        for group in ((self.caption, self.review, self.dismiss, self.status), (self.origin,self.direction,self.goal,self.moving_goal),
                      (self.auto, self.manual), (self.green, self.red),
                      (self.value, self.minus, self.speed, self.plus),
                      (self.side,self.angle),self.presets):
            row = QHBoxLayout()
            for w in group:
                row.addWidget(w, 1 if w in (self.goal,self.moving_goal,self.caption,self.speed) else 0)
            box.addLayout(row)
        box.addWidget(self.hint)
        box.addWidget(self.action)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.mode(False)

    def configure(self):
        if not self.map.editable:
            return
        dialog = QDialog(self)
        dialog.setWindowTitle("통행 제한")
        layout = QGridLayout(dialog)
        layout.addWidget(QLabel("통행을 막을 구간을 선택하세요   ·   "+self.direction.currentText()),0,0,1,2)
        buttons = {}
        keys = [a+"-"+b for a,rows in CLOCKWISE.items() for b,_ in rows] if self.cw() else ROADS
        for i, key in enumerate(keys):
            a,b = key.split("-")
            btn = QPushButton(LABELS.get(a, "노랑")+" → "+LABELS[b])
            btn.setCheckable(True)
            btn.setMinimumSize(200,43)
            btn.setStyleSheet("QPushButton:checked{background:#b91c37;color:white}")
            btn.setChecked(key in self.map.blocked)
            buttons[key] = btn
            layout.addWidget(btn,1+i//2,i%2)
        for i, (label,handler) in enumerate((("취소",dialog.reject),("적용 · 경로 재탐색",dialog.accept))):
            btn = QPushButton(label)
            btn.clicked.connect(handler)
            layout.addWidget(btn,6,i)
        if dialog.exec() and self.map.editable:
            self.map.blocked = {k for k,b in buttons.items() if b.isChecked()}
            self.blocks[self.direction.currentData()] = self.map.blocked
            self.replan()
        dialog.deleteLater()

    def context(self):
        return (self.data.get("session"),self.data.get("phase"),self.fresh(),
                self.direction.currentData(),tuple(sorted(self.all_blocks())),self.goal.currentData(),self.speed.value(),
                self.origin.currentData(),self.data.get("camera_session"))

    def all_blocks(self):
        return self.blocks["ccw"] | self.blocks["cw"] | self.map.blocked

    def may_redirect(self):
        d = self.data
        return bool(self.live and d.get("interactive") and d.get("phase")=="driving"
                    and d.get("leg")=="road" and self.mine() and self.fresh() and self.focused()
                    and not (self.sending or self.asked or d.get("target") or d.get("braking") or self.cancelling)
                    and self.map.scene and not self.map.scene["stale"])

    def pick(self,key):
        if self.map.editable:
            self.goal.setCurrentIndex(self.goal.findData(key))
        elif (self.may_redirect() and key in self.seen and key in PADS
              and key!=self.spec["goal"] and self.send("target",key)):
            self.sending,self.asked = monotonic(),key
            self.event.emit("목적지 전송 · "+LABELS[key])
            self.display()

    def accepting(self):
        return (not self.data.get("pivot_only") and self.focused() and not self.busy() and not self.cancelling
                and (not self.data or (self.fresh() and self.data.get("phase") == "ready")))

    def can_consult(self):
        return (self.opened and not self.busy() and (not self.cancelling or self.data.get("phase") in FINAL)
                and not self.proposed
                and not self.sending and not (self.latest and self.latest[1].get("phase") in ACTIVE))

    def suggestions(self):
        if not self.can_consult() or not self.live or self.data.get("pivot_only") or self.data.get("fixed"):
            return {}
        if self.data and (not self.fresh() or self.data.get("phase")!="ready"):
            return {}
        choices = {}
        for goal in PADS:
            if goal in self.seen and goal!=self.origin.currentData():
                try:
                    choices[goal] = self.automatic(goal)
                except ValueError:
                    pass
        return choices

    def select_suggestion(self,context,goal,route):
        # This path never enters pick(), which also supports in-motion commands.
        if (not self.isVisible() or self.context()!=context or not route
                or self.suggestions().get(goal)!=route):
            self.event.emit("경로 상태가 바뀌어 제안을 취소했습니다")
            return False
        self.preview_only = not self.data
        self.goal.setCurrentIndex(self.goal.findData(goal))
        self.mode(False)
        self.event.emit("AI 제안 선택 · "+LABELS[goal]+" · 미승인")
        return True

    def mirror(self):
        if not self.server:
            return
        fresh = self.fresh()
        view = dict(live=self.live, online=fresh, phase=self.caption.text(),
                    epoch=self.last_phase[0][-6:] if self.last_phase else None,
                    goal=self.current_goal(), speed=self.speed.value()/100.,
                    location=self.location, point=self.map.point,
                    previous=self.map.previous or not fresh,
                    blocked=sorted(self.all_blocks()),direction=self.data.get("heading",self.direction.currentData()),
                    discovered=sorted(self.seen),path=self.spec["path"] if self.spec and not self.data.get("pivot_only")
                    and not self.data.get("target") else [])
        self.allowed = []
        changing = self.may_redirect()
        for goal in PADS if self.live else OBS["stops"]:
            if self.live and goal not in self.seen:
                continue
            try:
                if changing:
                    if goal==self.spec["goal"]:
                        continue
                else:
                    self.automatic(goal)
                self.allowed.append(goal)
            except ValueError:
                pass
        self.proposed = self.inbox.update(self.context(),view,self.allowed if self.accepting() or changing else [])
        self.review.setVisible(bool(self.proposed))
        self.dismiss.setVisible(bool(self.proposed))
        if self.proposed:
            self.action.setEnabled(False)
        self.status.setVisible(not self.proposed)
        if self.proposed:
            self.review.setText("PC · "+LABELS[self.proposed]+(" 이동" if changing else " 선택"))

    def decline(self):
        self.inbox.take(self.proposed,self.context())
        self.mirror()
        self.display()

    def accept_goal(self):
        g = self.proposed
        if self.may_redirect() and self.inbox.take(g,self.context()):
            self.pick(g)
            self.mirror()
            return
        if self.accepting() and self.inbox.take(g,self.context()):
            self.preview_only = not self.data
            self.goal.setCurrentIndex(self.goal.findData(g))
            self.mode(False)
            self.event.emit("PC 제안 선택 · "+LABELS[g]+" · 미승인")
            self.mirror()

    def cw(self):
        return self.direction.currentData()=="cw"

    def change_direction(self):
        self.map.blocked = self.blocks[self.direction.currentData()]
        self.changed()

    def mode(self, manual):
        self.auto.setChecked(not manual)
        self.manual.setChecked(manual)
        self.changed()

    def changed(self):
        goal = self.goal.currentData()
        self.green.setChecked(goal == "inner")
        self.red.setChecked(goal == "outer")
        self.replan()

    def automatic(self,goal):
        facing = self.direction.currentData()
        origin = self.origin.currentData()
        if self.live and not self.data.get("fixed") and (goal!="home" or origin!="home"):
            return fastest(goal,facing,self.speed.value()/100.,self.all_blocks(),origin,
                           ceiling=self.data.get("ceiling",1.))
        return plan(goal,blocked=self.map.blocked if self.cw() else restrictions(self.map.blocked),
                    direction=facing)

    def current_goal(self):
        if self.data.get("phase") in ACTIVE and self.data.get("destination"):
            return self.data["destination"]
        return self.goal.currentData()

    def replan(self):
        goal = self.goal.currentData()
        manual = self.manual.isChecked()
        stage = STOPS[goal][1]
        self.g_edit = goal in ("green","orange","home") if self.cw() else stage>=5
        self.r_edit = goal!="outer" if self.cw() else stage==9
        self.green.setChecked(goal=="inner" or (manual and self.g_edit and self.green.isChecked()))
        self.red.setChecked(goal=="outer" or (manual and self.r_edit and self.red.isChecked()))
        g = ("RIGHT" if self.cw() else "LEFT") if self.green.isChecked() else "STRAIGHT"
        r = ("LEFT" if self.cw() else "RIGHT") if self.red.isChecked() else "STRAIGHT"
        blocked = self.map.blocked if self.cw() else restrictions(self.map.blocked)
        direction = self.direction.currentData()
        try:
            if manual and self.origin.currentData()!="home":
                raise ValueError("manual start")
            self.spec = plan(goal,g,r,blocked,direction) if manual else self.automatic(goal)
            if not manual:
                path = self.spec["path"]
                cw = self.spec.get("direction")=="cw"
                self.g_edit = ("purple" if cw else "green") in path[:-1]
                self.r_edit = ("home" if cw else "red") in path[:-1] or (cw and path[0]=="start")
                g, r = self.spec["green"], self.spec["red"]
                self.green.setChecked(g != "STRAIGHT")
                self.red.setChecked(r != "STRAIGHT")
        except ValueError:
            self.spec = None
        self.green.setText("녹색   " + (TURN[g] if self.g_edit or goal=="inner" else "분기 전 도착"))
        self.red.setText("빨강   " + (TURN[r] if self.r_edit or goal=="outer" else "분기 전 도착"))
        self.map.spec = None if self.data.get("pivot_only") else self.spec
        self.map.update()
        self.display()

    def open(self):
        if self.opened:
            return
        self.opened = True
        if self.live:
            if not self.map.scene:
                self.load_floor()
            self.observer = Observer()
            self.inbox.scene = self.scene_data
        self.timer.start(45)
        if os.getenv("JETANK_TWIN","1" if self.live else "0") == "1":
            try:
                self.server = serve(self.inbox,os.getenv("JETANK_TWIN_HOST","0.0.0.0"),
                                    int(os.getenv("JETANK_TWIN_PORT","8094")))
            except (ValueError,OSError,OverflowError):
                self.event.emit("PC 트윈 연결 포트 확인 필요")
        try:
            import paho.mqtt.client as mqtt
            client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, clean_session=True,
                                 reconnect_on_failure=False)
            client.max_queued_messages_set(6)
            client.on_connect = lambda c, *_: c.subscribe(self.prefix+"status", qos=0)
            client.on_message = self.receive
            client.connect(os.getenv("JETANK_BROKER", "127.0.0.1"),
                           int(os.getenv("JETANK_BROKER_PORT", "1883")), 15)
            self.link = client
            client.loop_start()
        except (OSError, ImportError, AttributeError, ValueError):
            self.event.emit("목적지 MQTT 연결 실패 · 탭을 다시 여세요")

    def receive(self, client, user, msg):
        if client is not self.link or msg.retain or len(msg.payload) > 1600:
            return
        try:
            data = json.loads(msg.payload)
            if (data["live"] is not self.live or data["onboard"] is not self.live or data["phase"] not in PHASES
                    or type(data["seq"]) is not int or not isinstance(data["session"], str)
                    or not isinstance(data["run"], str) or not isinstance(data["reason"], str)
                    or (data["point"] is not None and (len(data["point"]) != 2 or
                        not all(type(n) is int and 0 <= n <= 1280 for n in data["point"])))):
                return
            spin = data.get("pivot_only",False)
            if type(spin) is not bool or (spin and (not self.live or data["fixed"] is not True
                    or data["cruise"]!=PWM or data["ceiling"]!=PWM)):
                return
            if data.get("spec") is not None:
                (checked_turn if spin else checked)(data["spec"])
            if (not valid_cruise(data.get("cruise")) or not valid_cruise(data.get("ceiling"))
                    or data["cruise"] > data["ceiling"] or type(data.get("fixed")) is not bool
                    or (data.get("pose") is not None and not valid_pose(data["pose"]))):
                return
            self.latest = monotonic(), data
        except (KeyError, ValueError, TypeError, RecursionError):
            return

    def fresh(self):
        return bool(self.link and self.link.is_connected() and monotonic()-self.received < 1.)

    def chosen(self):
        if self.data.get("pivot_only"):
            return specification(self.side.currentData(),self.angle.value())
        return self.spec

    def send(self, op, goal=None):
        if not self.link or not self.data or (op != "stop" and not self.fresh()):
            return False
        d = self.data
        msg = dict(session=d["session"], owner=self.owner, seq=d["seq"],
                   token=d.get("token"), op=op)
        if op in ("reserve", "start"):
            msg["spec"] = self.chosen()
            msg["cruise"] = self.speed.value()/100.
            if (self.live and not d.get("fixed") and not self.all_blocks() and self.spec
                    and self.spec["mode"] in ("auto","fastest")
                    and self.spec["green"]==self.spec["red"]=="STRAIGHT"):
                msg["interactive"] = True
        elif op=="target":
            msg["goal"] = goal
        return self.link.publish(self.prefix+"cmd", json.dumps(msg), qos=int(op != "echo")).rc == 0

    def busy(self):
        return bool(self.pending or self.data.get("phase") in ACTIVE)

    def focused(self):
        return self.opened and self.isVisible() and self.window().isActiveWindow()

    def proceed(self):
        if self.proposed or not self.chosen() or not self.focused() or self.cancelling or self.pending:
            return
        phase = self.data.get("phase")
        if phase == "ready":
            op = "reserve"
        elif phase == "reserved" and self.mine():
            op = "start"
        else:
            return
        if self.send(op):
            self.pending = monotonic()
            self.display()

    def mine(self):
        return (self.data.get("owner") == self.owner and self.data.get("spec") == self.chosen()
                and self.data.get("cruise") == self.speed.value()/100.)

    def position(self, packet, changed):
        if changed:
            spin = packet.get("pivot_only",False)
            self.origin.setVisible(not spin and self.live)
            if packet["fixed"] and not spin:
                self.origin.setCurrentIndex(0)
                self.direction.setCurrentIndex(1)
            for w in self.pivot_widgets:
                w.setVisible(spin)
            for w in (self.goal,self.direction,self.auto,self.manual,self.green,self.red,
                      self.value,self.speed,self.minus,self.plus):
                w.setVisible(not spin)
            self.map.spec = None if spin else self.spec
            self.map.point = None
            self.location = "위치 대기"
            if spin and self.road_speed is None:
                self.road_speed = self.speed.value()
            self.speed.setMaximum(round(packet["ceiling"]*100))
            if not spin and self.road_speed is not None:
                self.speed.setValue(self.road_speed)
                self.road_speed = None
            if packet["fixed"] or packet["phase"] in ACTIVE:
                self.speed.setValue(round(packet["cruise"]*100))
            self.replan()
        if packet.get("pivot_only"):
            self.location = "제자리 회전 · 경로 주행 없음"
            self.map.update()
            return
        if self.observer and packet["phase"]=="driving" and packet.get("leg","road")=="road":
            sid = packet.get("camera_session",packet["session"])
            if self.observer.session != sid:
                self.observer.session = sid
                self.map.render_scene(None)
                # Keep the names from earlier visits. Pixel coordinates only
                # belong to the new local map, never project old polygons onto it.
        if not self.live:
            self.location = "좌표 재생 · 영상 없음"
        self.map.update()

    def scene_data(self):
        return self.map.scene

    def load_floor(self):
        try:
            data = json.loads(self.saved.read_bytes())
            if data.get("version")!=2 or not data["stale"]:
                return
            from agv_system.phase12.floor import distinct
            data["zones"] = distinct(data["zones"])
            if data.get("direction") in ("cw","ccw"):
                self.direction.setCurrentIndex(self.direction.findData(data["direction"]))
            self.map.render_scene(data)
            self.location = "마지막 관측"
            for key in data.get("known",()):
                if key in PADS:
                    self.seen.add(key)
                    self.goal.view().setRowHidden(self.goal.findData(key),False)
            for zone in data["zones"]:
                self.seen.add(zone["key"])
                self.goal.view().setRowHidden(self.goal.findData(zone["key"]),False)
        except (ImportError,OSError,ValueError,KeyError,TypeError):
            pass

    def save_floor(self):
        scene = self.map.scene
        identity = self.data.get("session"),bool(scene and scene.get("loop"))
        if not scene or self.saved_id == identity:
            return
        # One bounded derived tile. Never persist the camera feed.
        try:
            tmp = self.saved.with_suffix(".tmp")
            tmp.write_text(json.dumps(dict(scene,stale=True,camera="",version=2,known=sorted(self.seen))))
            tmp.replace(self.saved)
            self.saved_id = identity
        except OSError:
            self.event.emit("마지막 지도 저장 실패")

    def observation(self):
        if not self.observer:
            return
        if self.observer.error:
            self.location = "영상 처리 연결 실패"
            return
        scene = self.observer.snapshot()
        if not scene:
            return
        if not self.fresh() or self.data.get("phase")!="driving":
            scene["stale"] = True
        if self.map.scene and all(self.map.scene[k]==scene[k] for k in ("revision","stale")):
            return
        scene["direction"] = self.data.get("heading",(self.data.get("spec") or {}).get("direction","ccw"))
        self.map.render_scene(scene)
        self.location = "마지막 관측" if scene["stale"] else (
            "영상 위치 추정" if scene["source"] in ("flow","aligned") else "이동량 추정")
        for z in scene["zones"]:
            key = z["key"]
            if key not in self.seen:
                self.seen.add(key)
                self.goal.view().setRowHidden(self.goal.findData(key),False)
                self.event.emit("작업 구역 관측 · "+LABELS[key])

    def stop(self):
        if self.data and self.data.get("phase") not in FINAL:
            self.cancelling = True
            self.send("stop")
            self.display()

    def refresh(self):
        if self.latest:
            stamp, packet = self.latest
            if stamp > self.received:
                changed = packet["session"] != self.data.get("session")
                if changed and self.busy() and self.fresh():
                    self.stop()
                    return
                if changed or packet["seq"] > self.data["seq"]:
                    if changed:
                        self.asked = self.sending = None
                        if self.preview_only:
                            self.goal.setCurrentIndex(self.goal.findData("home"))
                            self.mode(False)
                            self.preview_only = False
                        self.cancelling = False
                        self.pending = 0.
                    if packet["phase"] != self.data.get("phase"):
                        self.pending = 0.
                    self.received, self.data = stamp, packet
                    if packet.get("target") or packet["phase"] in FINAL:
                        self.sending = None
                    self.position(packet, changed)
                    phase = packet["phase"]
                    key = (packet["session"], phase)
                    if self.last_phase != key:
                        if phase in FINAL:
                            self.result = assistant.snapshot(packet)
                            if self.live and os.getenv("QT_QPA_PLATFORM")!="offscreen":
                                try:
                                    assistant.save_last(self.result)
                                except OSError:
                                    self.event.emit("최근 작업 요약 저장 실패")
                        if (phase=="arrived" and packet.get("destination") in PADS
                                and self.live and self.mine() and not packet.get("fixed")
                                and self.auto.isChecked() and packet.get("zero") is True):
                            self.origin.setCurrentIndex(self.origin.findData(packet["destination"]))
                            self.direction.setCurrentIndex(self.direction.findData(packet["heading"]))
                            self.goal.setCurrentIndex(self.goal.findData("home"))
                        name = ("회전 · " if packet.get("pivot_only") else "")+PHASES[phase]
                        self.event.emit(self.title+" · "+packet["run"][:12]+" · "+name)
                        self.last_phase = key
                    if phase in ("reserved", "driving") and self.mine():
                        if self.focused() and not self.cancelling and self.fresh():
                            self.send("echo")
                        else:
                            self.stop()
        if self.pending and monotonic()-self.pending >= 1.25:
            self.pending = 0.
            self.stop()
        if not self.fresh():
            if self.busy():
                self.cancelling = True
            if self.map.point and not self.map.previous:
                self.map.previous = True
                self.location = "마지막 위치 · 연결 끊김"
                self.map.update()
        if not self.data.get("pivot_only") and self.data.get("leg")!="turn":
            self.observation()
        if self.data.get("phase") in FINAL and self.observer and self.observer.session==self.data.get("camera_session",self.data.get("session")):
            spec = self.data.get("spec") or {}
            if (self.data["phase"]=="arrived" and self.data.get("onboard")
                    and self.data.get("zero") is True and spec.get("goal")=="home"
                    and not self.data.get("target") and spec.get("origin","home")=="home"):
                self.observer.request = (self.data["session"],spec.get("direction","ccw"))
            self.save_floor()
        self.display()
        self.mirror()

    def display(self):
        phase = self.data.get("phase")
        fresh = self.fresh()
        edit = not self.busy() and not self.cancelling
        if phase in FINAL:
            edit = True
        spin = self.data.get("pivot_only",False)
        moving = phase=="driving" and not spin
        self.moving_goal.setVisible(moving)
        self.goal.setVisible(not moving and not spin)
        if moving:
            heading = "시계" if self.data.get("heading")=="cw" else "반시계"
            self.moving_goal.setText("목표 "+LABELS[self.current_goal()]+" · "+heading)
        self.map.editable = edit and not spin
        self.map.selectable = self.may_redirect()
        self.map.selected = None if edit else self.data.get("destination")
        self.origin.setEnabled(edit and not self.data.get("fixed") and self.auto.isChecked())
        self.manual.setEnabled(edit and self.origin.currentData()=="home")
        self.direction.setEnabled(edit and self.live and not self.data.get("fixed"))
        for b in (self.goal, self.auto):
            b.setEnabled(edit)
        for b in (self.speed, self.minus, self.plus):
            b.setEnabled(edit and not self.data.get("fixed"))
        level = STOPS[self.goal.currentData()][1]
        self.green.setEnabled(edit and self.manual.isChecked() and self.g_edit)
        self.red.setEnabled(edit and self.manual.isChecked() and self.r_edit)
        ready = phase == "ready"
        reserved = phase == "reserved" and self.mine()
        self.action.setEnabled(bool(self.chosen() and fresh and not self.pending and not self.cancelling
                                    and (ready or reserved)))
        self.action.setText("응답 대기 중" if self.pending else
                            "주행 중 · 설정 잠김" if phase == "driving" else
                            "정지 확인 중" if phase in ("stopping", "verifying") else
                            "주행 종료" if phase in FINAL else
                            ("실차 주행 시작" if self.live else "기록 재생 시작") if reserved
                            else "경로 승인 · 예약")
        text = PHASES.get(phase, "현장 준비 대기" if self.live else "재생 대기")
        if phase not in FINAL and self.cancelling:
            text = "정지 미확인"
        elif phase and not fresh and phase not in FINAL:
            text = "연결 끊김"
        self.caption.setText(text)
        zero = self.data.get("zero") is True
        self.status.setText(("실차 출력 0" if self.live else "모의 출력 0") if zero else
                            self.title+" · "+(self.data.get("run") or "대기")[:10])
        why = self.data.get("reason")
        hint = ("경로 연결 끊김 · 현장에서 정지를 확인하세요" if self.busy() and not fresh else
                "정지 요청 중 · 현장 확인 필요" if self.cancelling and phase not in FINAL else
                REASONS.get(why, "종료 사유 확인 필요") if why and why != "finish" else
                "이 화면에서 예약한 경로가 아닙니다" if self.busy() and not self.pending and not self.mine() else
                "노랑 출발 · 차량이 향한 방향을 선택하세요" if not phase else
                "출발 준비 중" if phase == "waiting" else
                "경로를 확인하고 별도로 출발하세요" if reserved else
                ("%s · PWM %.2f" % ("목표 감속 · 중앙 정렬" if self.data.get("braking") else
                 "전방 표식 %d / 5" % self.data.get("stage", 0), self.data.get("pwm") or 0.))
                if phase == "driving" and self.data.get("onboard") else
                "기록 경유지  %d / 8" % min(self.data.get("stage", 0), 8) if phase == "driving" else
                "표식 기반 정차 추정 · 출력 0" if phase == "arrived" and self.data.get("onboard") else
                "새 주행은 현장에서 다시 준비하세요" if phase in FINAL else
                "선택한 분기를 지도에서 확인하세요")
        if edit and phase in (None,"ready"):
            if not self.spec:
                hint = "통행 제한 · 선택한 경로로 갈 수 없습니다"
            elif self.map.blocked and self.auto.isChecked():
                hint = "구간 차단 반영 · 재탐색 경로를 확인하세요"
            elif self.cw() and self.goal.currentData()!="home":
                hint = "시계 방향 · 개별 정차 위치는 추가 검증 필요"
            elif self.goal.currentData() not in OBS['stops']:
                hint = "통과 기록 있음 · 정차점 실측 미확인"
            elif self.preview_only:
                hint = "PC 제안 미리보기 · 연결 시 다시 선택하세요"
        if not spin and self.spec and self.spec.get("mode")=="fastest" and (
                ((ready or reserved) and fresh and not self.cancelling) or not phase or phase in FINAL):
            s = self.spec
            turn = "좌 180° 후 " if s["pivot"]=="LEFT" else "우 180° 후 " if s["pivot"] else ""
            hint = "%s%s · 약 %.1f초"%(turn,"시계" if s["direction"]=="cw" else "반시계",s["seconds"])
        if not spin and phase=="driving" and fresh and self.mine() and not self.cancelling:
            self.green.setText("녹색   "+TURN[self.spec["green"]])
            self.red.setText("빨강   "+TURN[self.spec["red"]])
            if self.data.get("leg")=="turn":
                self.caption.setText("방향 전환 중")
                hint = "제자리 회전  %d° / 180°"%self.data["stage"]
            elif self.data.get("target"):
                change = self.data["change"]
                hint = LABELS[self.data["target"]]+" · "+dict(pending="수신 확인 중",direct="바로 이동",
                    lap="노랑 통과 후 이동",late="변경 불가 · 기존 경로 유지",
                    pivot="회전 후 이동" if self.data.get("heading")!=self.spec.get("direction","ccw")
                    else LABELS.get(self.data.get("via"),"")+"에서 180° 회전").get(change,"확인 중")
            elif self.sending:
                hint = LABELS[self.asked]+(" · 수신 미확인" if monotonic()-self.sending>1.25 else " · 전송 중")
            elif self.map.selectable:
                self.action.setText("지도에서 목적지 선택 가능")
        if phase=="arrived" and self.data.get("destination") and not spin and self.goal.currentData()=="home":
            hint = LABELS[self.data["destination"]]+" 정차 확인 · 다음 출발 위치 확인"
        if spin:
            for w in self.pivot_widgets:
                w.setEnabled(ready and edit and fresh)
            desc = "{} {}°".format(self.side.currentText(), self.angle.value())
            if ready or reserved:
                self.action.setText("응답 대기 중" if self.pending else
                                    desc+" 회전 시작" if reserved else "제자리 회전 승인 · 예약")
            if not self.cancelling and (fresh or phase in FINAL):
                self.caption.setText(dict(ready="제자리 회전",reserved="회전 예약",
                    driving="회전 중",verifying="각도 확인 중",arrived="회전 완료",
                    stopped="회전 중단").get(phase,text))
                if ready:
                    hint = "정지 확인까지 약 %.1f초" % estimate_seconds(self.angle.value(),self.side.currentData(),True)
                elif reserved and self.mine():
                    hint = "차체와 집게팔 주변을 확인하세요"
                elif phase=="driving" and self.mine():
                    hint = "추정 %d° / %d°  ·  PWM %.2f" % (
                        self.data.get("stage",0),self.angle.value(),self.data.get("pwm") or 0.)
                elif phase=="arrived":
                    hint = "회전 후 정지 · 경로 주행은 별도 승인"
                elif why=="rest":
                    hint = "목표 각도 또는 정지 미확인"
            if phase in FINAL:
                self.action.setText("회전 종료")
        self.hint.setText(hint)

    def shutdown(self):
        if self.busy():
            self.stop()
        self.timer.stop()
        if self.observer:
            self.observer.close()
            self.observer = None
            self.inbox.scene = None
        if self.server:
            self.inbox.update(None,{},[])
            self.server.shutdown()
            self.server.server_close()
            self.server = None
        self.review.hide()
        self.dismiss.hide()
        self.proposed = None
        self.status.show()
        if self.link:
            self.link.disconnect()
            self.link.loop_stop()
            self.link = None
        self.opened = False
        self.latest = None
        self.data = {}
        self.pending = self.received = 0.
        self.cancelling = False
        self.map.point = None
        self.location = "마지막 관측" if self.map.scene else "위치 대기"
        self.speed.setMaximum(100)
        self.speed.setValue(75)
        self.display()
