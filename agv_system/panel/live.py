"""Design 2 on the Pi. Commands go to the console and its MotorDouble bridge only."""
import os
from pathlib import Path
from time import monotonic
from PySide6.QtCore import QEvent, QTimer
from PySide6.QtGui import QFont, QFontDatabase
from agv_system.panel_preview.console import Console
from agv_system.panel_preview.model import NAMES, ACTIONS
from agv_system.panel_preview.paint import text, LEFT, INK, SUB, BLUE, line, font
from agv_system.phase12.bridge import Offers, serve
from . import assistant
from .client import Client
from .ko import STATES, sync_text
from .live_floor import CameraFloor, Maps
from .live_map import Camera, Interface, MeasuredLayer

MOVING = {"MANUAL_ACTIVE", "AUTO_ACQUIRE", "AUTO_ACTIVE", "AUTO_LOCAL"}
RECOVERY = {"LINK_LOST", "BLOCKED", "FAULT"}
STOP_REASONS = {
    "MOTOR_LEASE_EXPIRED": "출력 기한 만료",
    "TRACK_NOT_ACQUIRED": "출발 전 주행선 확인 실패",
    "TRACK_LOST": "주행선 인식 중단",
    "OBSERVATION_EXPIRED": "주행 판단 지연",
    "OUTPUT_EXPIRED": "제어 응답 지연",
}


class LivePanel(Console):
    live_ui = True
    exit_title = "제어 화면 종료"
    exit_question = "작업을 종료하고 제어 화면을 닫을까요?"
    fresh_question = "현재 위치에서 새 지도를 만듭니다. 저장하지 않은 관측을 지울까요?"

    def __init__(self, port=8074, root="phase12deploy"):
        fonts = Path(__file__).resolve().parents[2] / "fonts/usr/share/fonts/truetype/nanum"
        if "NanumGothic" not in QFontDatabase.families():
            for path in fonts.glob("NanumGothic*.ttf"):
                QFontDatabase.addApplicationFont(str(path))
            font.cache_clear()
        super().__init__(Interface(self, Maps(root)), camera=Camera(), layer=MeasuredLayer())
        if "NanumGothic" in QFontDatabase.families():
            self.setFont(QFont("NanumGothic", 11))
        self.storage_name = "RPi 5"
        session = os.environ.get("JETANK_FIELD_SESSION", "")
        self.field = bool(session)
        self.drive_label = "실차 제어" if self.field else "모터 대역"
        self.setWindowTitle("JETANK  |  통합 주행 화면  ·  " + self.drive_label)
        self.client = c = Client(port)
        c.field_session = session
        c.timer.setInterval(16)
        self.floor = CameraFloor()
        self.snapshot = self.source = self.token = self.latest = None
        self.intent = self.sent = self.proposal = self.pending_goal = None
        self.name, self.running = "OFFLINE", False
        self.mirror_time = self.until_action = 0
        self.last_paint = self.last_report = 0
        self.last_ack = self.server = None
        self.exiting = self.disposed = False
        self.result = assistant.load_last()
        self.offers = Offers()
        self.offers.scene = lambda: self.snapshot
        if os.getenv("JETANK_TWIN", "0") == "1":
            try:
                self.server = serve(self.offers, os.getenv("JETANK_TWIN_HOST","0.0.0.0"),
                                    int(os.getenv("JETANK_TWIN_PORT","8094")))
            except (OSError, ValueError, OverflowError):
                self.m.log("PC 트윈 포트 확인 필요")
        c.pad_speed = self.m.pwm / 100.
        c.state.connect(self.render)
        c.event.connect(self.m.log)
        c.clear.connect(self.freeze)
        c.observation.connect(self.floor.put)
        c.image.connect(self.preview_frame)
        self.m.log("실차 제어 · 조작 시 실제 궤도 구동" if self.field else "모터 대역으로 연결 시작")

    @property
    def data(self):
        return self.client.data

    def event(self, event):
        result = super().event(event)
        if hasattr(self, "client") and not self.disposed:
            if event.type() == QEvent.WindowActivate:
                self.client.activate(True)
            elif event.type() in (QEvent.WindowDeactivate, QEvent.Hide):
                self.intent = None
                self.client.activate(False)
        return result

    def preview_frame(self, image, token, number):
        self.camera.image, self.camera.fresh, self.token = image, True, token
        self.update()

    def freeze(self):
        self.token = None
        self.camera.fresh = False
        self.update()

    def paintEvent(self, event):
        super().paintEvent(event)
        if self.token and not self.dialog:
            token, self.token = self.token, None
            QTimer.singleShot(0, lambda: self.client.painted(token))
        elif self.token:
            # A covered frame cannot authorize movement. Keep the map worker fed.
            self.token = self.client.painting = None

    def header(self):
        super().header()
        if self.proposal:
            self.button("records",535,9,113,39,"PC · "+NAMES[self.proposal],"pin","soft",13)
        ready = self.m.online and not self.intent and "stop" not in self.client.busy
        title = ("처리 중" if self.intent else "정지 재확인" if self.stop_waiting() else
                 "연결 복구" if self.name=="LINK_LOST" else "상태 복구" if self.name in RECOVERY else
                 "작업 종료" if self.running and self.data.get("owner") else
                 "실차 준비" if self.field else "작업 시작")
        self.button("run", 423, 9, 104, 39, title, None, "soft" if self.running else "primary", 14, ready)

    def stop_waiting(self):
        return bool(self.client.stop_id or self.data.get("stop_pending"))

    def request_setup(self, intent):
        self.sent, self.intent = None, intent
        self.setup_link = self.client.context[:2] if self.client.context else None
        self.setup_owned = self.data.get("owner", False)
        self.until_action = monotonic()+9.

    def progress(self):
        # Only non-moving transitions can be sequenced. START_AUTO requires its own tap.
        c, d = self.client, self.data
        if not self.intent:
            return
        now = monotonic()
        # ACK and status can arrive in different polls. Wait for a matching
        # snapshot, but never continue a setup across a reconnect or owner loss.
        if (now > self.until_action or not c.active or not d.get("transport")
                or not self.setup_link
                or self.m.online and (not c.context or self.setup_link != c.context[:2]
                                      or self.setup_owned and not d.get("owner") and self.intent != "end")):
            self.intent = None
            self.exiting = False
            self.tell("작업 응답을 확인하세요. 기록에서 상태를 볼 수 있습니다.")
            return
        if not self.m.online:
            return
        self.setup_owned = d.get("owner", False)
        if (not c.focused or self.stop_waiting() or d.get("pending")
                or "command" in c.busy or not d.get("seen")):
            return
        s = d["state"]
        if self.intent == "end":
            if not d["owner"]:
                self.intent = None
                if self.exiting:
                    self.shutdown()
                return
            if not d["zero_confirmed"]:
                return
            op = "END_RUN" if self.running else "RELEASE"
        elif not d["owner"]:
            if not d["zero_confirmed"] or s.get("session_id"):
                return
            op = "CLAIM"
        elif not d["enabled"]:
            return
        elif self.name in RECOVERY:
            if self.intent != "recover" or not d["zero_confirmed"]:
                self.intent = None
                return
            op = "RESET"
        elif not self.running:
            if self.name != "STANDBY" or not d["storage"]["can_open"]:
                return
            op = "OPEN_RUN"
        elif not d["storage"]["opened"] or self.name == "STOPPING":
            return
        elif s["mode"] != ("MANUAL" if self.m.manual else "AUTO"):
            op = "SET_MODE"
        else:
            self.intent = None
            return
        if self.sent == op:
            return
        fields = {"OPEN_RUN":dict(environment="mat"),
                  "SET_MODE":dict(mode="MANUAL" if self.m.manual else "AUTO")}
        if c.command(op, **fields.get(op, {})):
            self.sent = op

    def render(self, d):
        c, m = self.client, self.m
        m.online = bool(d.get("current"))
        s = d.get("state", {}) if m.online else {}
        name = s.get("state", "OFFLINE")
        if name != self.name:
            print("AGV", name, flush=True)
            if self.name=="MANUAL_ACTIVE" and c.held:
                c.held = None
                self.tell("수동 입력이 끊겼습니다. 버튼을 놓고 다시 눌러 주세요.")
            if name in RECOVERY:
                m.log(STATES[name]+" · 출력 재확인 필요")
            self.name = name
        if m.online and self.source != s["boot_id"]:
            self.source = s["boot_id"]
            self.reset_map()
        self.running = bool(s.get("run_id"))
        if d.get("requests"):
            req = d["requests"][-1]
            ack = req["id"], req["result"]
            if ack != self.last_ack and req["result"] in ("REJECTED","ABORTED","UNCONFIRMED"):
                if req["op"] == self.sent:
                    self.intent = None
                    self.exiting = False
                self.tell(self.m.history[0][1])
            self.last_ack = ack
        self.progress()
        if (name == "MANUAL_READY" and m.manual and not self.intent and not self.dialog
                and not d.get("armed") and not c.held and not c.neutral and c.can_move()):
            c.release(neutral=True)
        m.motion = ("road" if name.startswith("AUTO_") and name in MOVING else
                    c.held or "manual" if name=="MANUAL_ACTIVE" else None)
        m.badge = ("정지 확인" if c.stop_id or d.get("stop_pending") else
                   "중립 확인" if name=="MANUAL_READY" and not d.get("armed") else
                   ACTIONS.get(m.motion) or STATES.get(name, "확인 필요"))
        if self.intent:
            m.hint = "차량과 작업 상태를 확인하고 있습니다."
        elif not m.online:
            m.hint = "AGV 연결을 기다리고 있습니다."
        elif self.stop_waiting():
            m.hint = "정지 응답 대기 중 · 지연 시 정지 재확인"
        elif name=="LINK_LOST":
            m.hint = "제어 연결이 만료됐습니다. 연결 복구를 누르세요."
        elif name in RECOVERY:
            cause = STOP_REASONS.get(d.get("stop_reason"))
            m.hint = (cause + " · 상태 복구" if cause else "기록 확인 후 상태 복구를 누르세요.")
        elif not (d.get("owner") and self.running):
            m.hint = "주변 확인 후 실차 준비를 누르세요." if self.field else "상단의 작업 시작을 눌러 주세요."
        elif name == "STANDBY":
            m.hint = "수동 또는 자동을 눌러 다시 준비하세요."
        elif name == "MANUAL_READY" and not self.camera.fresh:
            m.hint = "영상 대기 중 · 수동 모드를 유지합니다."
        elif name == "MANUAL_READY" and not d["armed"]:
            m.hint = "전방 영상과 중립 응답을 확인하고 있습니다."
        else:
            m.hint = "누르는 동안 이동하고 떼면 정지합니다."
        if d.get("video_id") and not self.last_paint:
            self.last_paint = d["video_id"]
            print("Qt display confirmed", self.last_paint, flush=True)
        view = name, m.hint, m.badge, self.intent, self.running, self.stop_waiting(), d.get("owner"), "stop" in c.busy
        if self.latest != view:
            self.latest = view
            self.update()

    def press(self, direction):
        c = self.client
        if (not self.m.manual or self.dialog or self.intent or self.name != "MANUAL_READY"
                or not c.can_move() or not self.data.get("armed")):
            self.tell(self.m.hint)
            return
        self.m.clear_plan()
        if self.m.archived:
            self.use_live()
        c.press(direction)
        if c.held:
            self.m.log("%s · 속도 %.2f" % (ACTIONS[direction], c.pad_speed))

    def halt(self, reason="정지"):
        self.held = self.key = None
        if not hasattr(self, "client") or self.disposed:
            return
        c = self.client
        if reason in ("버튼 해제", "키 해제", "버튼 이탈로 정지") and c.held:
            c.release()
        elif reason == "정지" or (not c.stop_id and (self.name in MOVING or c.held
                                or "command" in c.busy or self.data.get("pending"))):
            self.intent = None
            c.stop()
        self.m.approved = False
        self.update()

    def mode(self, manual):
        if self.m.manual == manual and self.name not in ("STANDBY", "AUTO_READY", "MANUAL_READY"):
            return
        if self.name in MOVING or self.client.held:
            self.halt()
        self.m.manual = manual
        self.m.clear_plan()
        if self.running and self.data.get("owner") and self.intent != "end":
            self.request_setup("mode")
        self.update()

    def reset_map(self):
        self.floor.reset()
        self.snapshot = None
        self.m.clear_plan()
        self.m.nearest, self.m.location = None, "위치 대기"
        self.m.show_scene(None)
        self.pending_goal = None

    def advance(self):
        now = monotonic()
        m = self.m
        latest = self.floor.latest
        if latest:
            received, scene = latest
            stale = now-received > .85 or not self.camera.fresh
            if (not self.snapshot or self.snapshot["revision"] != scene["revision"]
                    or self.snapshot["stale"] != stale):
                self.snapshot = dict(scene, stale=stale, direction=m.heading)
                if not m.archived:
                    m.show_scene(self.snapshot)
                    if not m.nearest:
                        m.location = "마지막 관측" if stale else "상대 위치"
                    if m.goal and m.goal not in m.seen:
                        m.clear_plan()
                if now-self.last_report > 30:
                    print("Floor", self.name, scene["idx"], scene["frames"], scene["coverage"], flush=True)
                    self.last_report = now
                self.update()
        footer = ("지도 모듈 확인 필요" if self.floor.error else
                  "저장 지도 · 실시간 복귀는 지도 관리" if m.archived else
                  "영상 연결 대기 · 마지막 관측 유지" if not self.camera.fresh else
                  "전방 영상으로 관측 준비 중" if not self.snapshot else
                  ("위치 추정 보류" if self.snapshot["source"]=="untracked" else "지면 관측")
                  + "   ·   %d회 갱신   ·   %d개 구역" % (self.snapshot["frames"], len(m.seen)))
        if m.footer != footer or self.notice and now >= self.until:
            m.footer = footer
            if now >= self.until:
                self.notice = ""
            self.update()
        if self.server and now-self.mirror_time >= .2:
            self.mirror_time = now
            self.mirror()

    def context(self):
        m = self.m
        return (self.source, self.data.get("state", {}).get("run_id"), self.name, m.nearest,
                m.heading, m.archived, m.pwm, tuple(sorted(m.seen)), m.goal)

    def can_consult(self):
        return not (self.name in MOVING or self.intent or self.client.held)

    def suggestions(self):
        if not self.can_consult() or not self.m.nearest:
            return {}
        return {k:self.m.route_to(k) for k in self.m.seen if k != self.m.nearest}

    def mirror(self):
        m = self.m
        view = dict(live=True, online=m.online, phase=m.badge+" · "+self.drive_label,
                    goal=m.goal, speed=m.pwm/100., location=m.location,
                    point=None, previous=not self.camera.fresh, blocked=[], epoch=None,
                    direction=m.heading, discovered=sorted(m.seen),
                    path=m.plan["path"] if m.plan else [])
        offer = self.offers.update(self.context(), view, self.suggestions() if m.online else [])
        if offer != self.proposal:
            self.proposal = offer
            self.update()

    def overlay(self):
        if self.dialog != "records":
            super().overlay()
            return
        self.frame("기록 · AI 도우미")
        p = self.p
        text(p,145,119,515,32,sync_text(self.data.get("storage",{})),13,BLUE,True,LEFT)
        for i,(stamp,msg) in enumerate(self.m.history[:6]):
            text(p,146,155+i*30,77,29,stamp,12,SUB,False,LEFT)
            text(p,226,155+i*30,425,29,msg,13,INK,True,LEFT)
        line(p,145,342,653,342)
        self.button("ai",145,356,239,50,"Qwen 도우미","spark","soft",15,self.can_consult())
        if self.proposal:
            self.button("offer",394,356,183,50,"PC 제안 · "+NAMES[self.proposal],None,"primary")
            self.button("decline",585,356,70,50,"거절")
        else:
            self.button("release",394,356,261,50,"작업 종료 및 제어권 반납",None,
                        "normal",14,bool(self.data.get("owner")))

    def position_dialog(self, record):
        if not (record["areas"] if record else self.m.seen):
            self.tell("관측된 작업 구역이 없습니다. 지도 관리에서 이전 지도를 선택할 수 있습니다.")
            return
        super().position_dialog(record)

    def choose(self, k):
        m = self.m
        if k not in m.seen:
            self.tell("관측된 구역만 선택할 수 있습니다.")
            return
        if m.manual:
            self.mode(False)
        if not m.nearest:
            self.pending_goal = k
            self.position_dialog(None)
            return
        super().choose(k)

    def use_live(self):
        m = self.m
        m.clear_plan()
        m.show_scene(self.snapshot)
        m.nearest, m.location = None, "상대 위치" if self.snapshot else "위치 대기"
        self.dialog = None
        self.update()

    def click(self, key):
        m, c = self.m, self.client
        self.notice = ""
        if key in ("manual","auto"):
            self.mode(key=="manual")
        elif key in ("run", "release"):
            self.dialog = None
            if self.stop_waiting():
                self.intent = None
                c.stop()
            elif key=="run" and self.name in RECOVERY:
                self.request_setup("recover")
            elif key=="release" or self.running and self.data.get("owner"):
                if self.name in MOVING or c.held:
                    self.halt()
                self.request_setup("end")
            else:
                self.request_setup("start")
        elif key=="road":
            if self.stop_waiting():
                self.tell("정지 재확인 후 새로 주행을 시작하세요.")
            elif self.name in RECOVERY:
                self.tell("상단에서 연결 또는 상태를 복구한 뒤 다시 눌러 주세요.")
            elif self.name=="AUTO_READY" and self.data.get("owner") and c.frame and not self.intent:
                if m.archived:
                    self.use_live()
                c.command("START_AUTO", max_pwm=m.pwm/100.)
            else:
                self.tell("작업 시작 후 자동 준비와 전방 영상을 확인하세요.")
        elif key=="go":
            if m.plan and not m.approved:
                m.approved = True
                m.log("목적지 경로 미리보기")
                self.tell("경로 확인 완료 · 이 화면에서는 목적지로 출발하지 않습니다.")
        elif key=="loop":
            if not m.preview(None):
                self.tell("출발 위치와 방향을 먼저 확인하세요.")
        elif key=="clear_plan":
            m.clear_plan()
        elif key=="default":
            if m.archived:
                self.use_live()
                return
            try:
                record = m.read(0)
                if record:
                    self.position_dialog(record)
                else:
                    self.tell("기본 관측 지도 없음")
            except (KeyError, TypeError, ValueError, OSError):
                self.tell("기본 관측 지도를 확인하세요.")
        elif key.startswith("save:") and m.empty:
            self.tell("저장할 관측이 없습니다.")
        elif key=="positioned":
            super().click(key)
            goal, self.pending_goal = self.pending_goal, None
            if goal:
                self.choose(goal)
        elif key=="confirm" and self.dialog=="fresh":
            self.reset_map()
            self.dialog = None
            self.tell("현재 전방 영상으로 새 관측 시작")
        elif key=="confirm" and self.dialog=="exit":
            self.dialog = None
            if self.data.get("owner"):
                self.exiting = True
                self.request_setup("end")
            else:
                self.shutdown()
        elif key=="ai":
            from .advice import Advice
            popup = Advice(self, self)
            if popup.exec() and popup.selection:
                context, goal, route = popup.selection
                if self.context()==context and self.suggestions().get(goal)==route:
                    self.dialog = None
                    self.choose(goal)
            popup.deleteLater()
        elif key in ("offer", "decline"):
            goal = self.proposal
            if self.offers.take(goal,self.context()) and key=="offer":
                self.dialog = None
                self.choose(goal)
            self.proposal = None
        elif key in ("network","summary","suggest","suggested"):
            return
        else:
            if key.startswith("load:") and not self.records[int(key.split(":")[1])]["areas"]:
                m.show_scene(self.records[int(key.split(":")[1])], True)
                m.clear_plan()
                m.nearest, m.location, self.dialog = None, "저장 지도", None
            else:
                if key in ("dismiss","dismiss_dialog"):
                    self.pending_goal = None
                super().click(key)
        self.update()

    def shutdown(self):
        if self.disposed:
            return
        self.closing = True
        self.halt("화면 종료")
        self.client.activate(False)
        self.client.timer.stop()
        self.clock.stop()
        self.disposed = True
        self.floor.close()
        if self.server:
            self.server.shutdown()
            self.server.server_close()
        self.close()
