"""800 × 480 operator view built on the team's Designer form."""
from collections import deque
from datetime import datetime
from pathlib import Path
from time import monotonic

from PySide6.QtCore import QRect, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFontDatabase, QPainter
from PySide6.QtWidgets import (
    QWidget, QMainWindow, QLabel, QPushButton, QHBoxLayout, QVBoxLayout,
    QStackedWidget, QProgressBar, QApplication, QSizePolicy,
)
from ui_form import Ui_MainWindow
from .client import Client
from .destination import Destination
from agv_system.phase12.mat import LABELS
from .ko import STATES, sync_text


class Preview(QWidget):
    painted = Signal(str)

    def __init__(self):
        super().__init__()
        self.image = self.token = None
        self.frozen = False
        self.setMinimumSize(230, 230)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def show_frame(self, image, token):
        self.image, self.token = image, token
        self.frozen = False
        self.update()

    def freeze(self):
        # Retain only the pixels. A repaint must never acknowledge an expired token.
        self.token = None
        self.frozen = self.image is not None
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.fillRect(self.rect(), Qt.GlobalColor.black)
        if self.image is not None:
            side = min(self.width(), self.height())
            p.setRenderHint(QPainter.SmoothPixmapTransform)
            p.drawImage((self.width()-side)//2, (self.height()-side)//2,
                        self.image.scaled(side, side, Qt.KeepAspectRatio, Qt.SmoothTransformation))
            if self.frozen:
                p.setRenderHint(QPainter.Antialiasing)
                area = QRect((self.width()-side)//2 + 10, (self.height()-side)//2 + 10,
                             side - 20, 38)
                p.setPen(Qt.NoPen)
                p.setBrush(QColor(15, 23, 42, 222))
                p.drawRoundedRect(area, 9, 9)
                p.setBrush(QColor("#ffc15b"))
                p.drawEllipse(area.x() + 12, area.y() + 15, 8, 8)
                p.setPen(Qt.white)
                p.drawText(area.adjusted(18, 0, 0, 0), Qt.AlignCenter,
                           "영상 연결 끊김  ·  마지막 화면")
        else:
            p.setPen(Qt.white)
            p.drawText(self.rect(), Qt.AlignCenter, "카메라 연결 대기 중")
        p.end()
        if self.token is not None and self.isVisible():
            token, self.token = self.token, None
            QTimer.singleShot(0, lambda: self.painted.emit(token))


def label(text, name="caption"):
    item = QLabel(text)
    item.setObjectName(name)
    return item


def row(parent, *widgets):
    box = QHBoxLayout()
    box.setSpacing(7)
    for w in widgets:
        if w is None:
            box.addStretch(1)
        else:
            box.addWidget(w)
            w.show()
    parent.addLayout(box)
    return box


class Panel(QMainWindow):
    def __init__(self, port=8074):
        super().__init__()
        fonts = Path(__file__).resolve().parents[2] / "fonts/usr/share/fonts/truetype/nanum"
        for font in fonts.glob("NanumGothic*.ttf"):
            QFontDatabase.addApplicationFont(str(font))
        self.ui = u = Ui_MainWindow()
        u.setupUi(self)
        self.setWindowTitle("JETANK 주행 제어")
        self.client = c = Client(port)
        self.log = deque(maxlen=50)
        self.samples = deque(maxlen=30)
        self.last_id = 0
        self.state_name = None
        self.need_close = self.closing = False
        self.setStyleSheet(STYLE)
        u.statusbar.hide()
        u.mainLayout.setContentsMargins(10, 8, 10, 7)
        u.headerLayout.setSpacing(7)
        u.appTitle.setText("JETANK    /    AGV 01")
        u.appSubtitle.setText("실시간 영상   ·   모터 모의 작동")
        u.commandViewBtn.setText("주행 제어")
        u.statusViewBtn.setText("기록")
        u.startBtn.setText("제어권 받기")
        u.startBtn.setMinimumWidth(141)
        u.startBtn.setObjectName("primary")
        u.commandViewBtn.setCheckable(True)
        u.statusViewBtn.setCheckable(True)
        self.route_button = QPushButton("목적지")
        self.route_button.setCheckable(True)
        self.route_button.setMinimumWidth(82)
        u.headerLayout.insertWidget(2, self.route_button)
        self.destination = Destination()
        self.advice = None
        self.ai = QPushButton("AI 도우미")
        self.ai.setMinimumWidth(141)
        self.ai.setObjectName("primary")
        self.ai.clicked.connect(self.consult)
        self.network = label("연결 끊김", "badge")
        u.headerLayout.insertWidget(u.headerLayout.count()-1, self.network)
        u.headerLayout.addWidget(self.ai)
        for panel in (u.sensingPanel, u.commandPanel):
            for child in panel.findChildren(QWidget):
                child.hide()
            layout = panel.layout()
            while layout.count():
                layout.takeAt(0)
            layout.setContentsMargins(12, 10, 12, 10)
            layout.setSpacing(8)
        u.contentLayout.insertWidget(0, u.sensingPanel)
        u.sensingPanel.setFixedWidth(336)
        left = u.sensingPanelLayout
        self.fps = label("영상 대기")
        u.sensingTitle.setText("AGV 카메라")
        row(left, u.sensingTitle, None, self.fps)
        self.preview = Preview()
        self.views = QStackedWidget()
        self.views.addWidget(self.preview)
        self.views.addWidget(self.destination.map)
        left.addWidget(self.views, 1)
        self.frame_num, self.run_id = label("프레임 —"), label("작업 없음")
        row(left, self.frame_num, None, self.run_id)
        right = u.commandPanelLayout
        self.mode, self.output = label("연결 중", "mode"), label("미확인", "output")
        self.track_header = QWidget()
        metadata = QVBoxLayout(self.track_header)
        metadata.setContentsMargins(0, 0, 0, 0)
        row(metadata, self.mode, None, self.output)
        self.tracks = []
        trackrow = QHBoxLayout()
        for side in ("왼쪽", "오른쪽"):
            name, val = label(side + " PWM"), label("—", "number")
            bar = QProgressBar()
            bar.setRange(0, 100)
            bar.setTextVisible(False)
            bar.setFixedHeight(7)
            col = QVBoxLayout()
            col.setSpacing(3)
            row(col, name, None, val)
            col.addWidget(bar)
            trackrow.addLayout(col)
            self.tracks.append((val, bar))
        metadata.addLayout(trackrow)
        right.addWidget(self.track_header)
        self.tabs = QStackedWidget()
        right.addWidget(self.tabs, 1)
        controls = QWidget()
        self.tabs.addWidget(controls)
        form = QVBoxLayout(controls)
        form.setSpacing(7)
        form.setContentsMargins(0, 4, 0, 0)
        self.run = QPushButton("작업 시작")
        self.auto = QPushButton("자동")
        self.manual = QPushButton("수동")
        for button in (self.manual, self.auto):
            button.setCheckable(True)
        row(form, self.run, self.auto, self.manual)
        self.action = QPushButton("자동 주행 시작")
        self.action.setObjectName("primary")
        form.addWidget(self.action)
        self.directions = (u.leftBtn, u.goBtn, u.rightBtn)
        for button, direction in zip(self.directions, ("left", "forward", "right")):
            button.setText({"left": "좌회전", "forward": "전진", "right": "우회전"}[direction])
            button.pressed.connect(lambda d=direction: c.press(d))
            button.released.connect(c.release)
        row(form, *self.directions)
        self.hint = label("", "hint")
        form.addWidget(self.hint)
        history = QWidget()
        self.tabs.addWidget(history)
        self.tabs.addWidget(self.destination)
        history_box = QVBoxLayout(history)
        history_box.setContentsMargins(0, 4, 0, 0)
        self.cloud = label("동기화 상태 확인 중", "output")
        history_box.addWidget(self.cloud)
        history_box.addWidget(u.commandTable)
        u.commandTable.show()
        u.commandTable.setReadOnly(True)
        u.commandTable.setMaximumBlockCount(50)
        u.commandTable.viewport().show()
        u.midBtn.setText("정지")
        u.midBtn.setFixedHeight(55)
        u.midBtn.setMinimumWidth(200)
        u.midBtn.show()
        right.addWidget(u.midBtn)
        self.message = label("제어 서비스 연결 중", "message")
        right.addWidget(self.message)
        self.message.setFixedHeight(19)
        self.message.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        u.commandViewBtn.clicked.connect(lambda: self.tab(0))
        u.statusViewBtn.clicked.connect(lambda: self.tab(1))
        self.route_button.clicked.connect(lambda: self.tab(2))
        self.destination.event.connect(self.note)
        self.destination.timer.timeout.connect(self.route_status)
        u.startBtn.clicked.connect(self.claim)
        self.run.clicked.connect(self.toggle_run)
        self.auto.clicked.connect(lambda: c.command("SET_MODE", mode="AUTO"))
        self.manual.clicked.connect(lambda: c.command("SET_MODE", mode="MANUAL"))
        self.action.clicked.connect(self.proceed)
        u.midBtn.clicked.connect(self.stop)
        c.state.connect(self.render)
        c.event.connect(self.note)
        c.image.connect(self.present)
        c.clear.connect(self.clear_video)
        self.preview.painted.connect(c.painted)
        self.reported = False
        c.stopped.connect(self.stopped)
        self.tab(0)
        self.render({})
        QApplication.instance().applicationStateChanged.connect(
            lambda _: c.activate(self.isActiveWindow() and self.isVisible()))

    def tab(self, page):
        was_route = self.tabs.currentIndex() == 2
        d = self.destination
        if was_route and page != 2 and d.busy() and d.fresh():
            self.note("주행을 먼저 정지하세요")
            page = 2
        if page == 2 and (self.client.data.get("owner") or self.client.stop_id):
            self.note("기존 제어권을 반납한 뒤 목적지를 선택하세요")
            page = self.tabs.currentIndex()
        if was_route and page != 2:
            d.shutdown()
        self.client.release()
        self.tabs.setCurrentIndex(page)
        self.views.setCurrentIndex(int(page == 2))
        self.track_header.setVisible(page != 2)
        self.ai.setVisible(page == 2)
        self.ui.startBtn.setVisible(page != 2)
        self.route_button.setChecked(page == 2)
        self.ui.commandViewBtn.setChecked(page == 0)
        self.ui.statusViewBtn.setChecked(page == 1)
        self.ui.sensingTitle.setText("작업 구역" if page == 2 else "AGV 카메라")
        self.ui.appSubtitle.setText(d.title+"   ·   목적지 주행" if page == 2 else "실시간 영상   ·   모터 모의 작동")
        if page == 2:
            d.open()
            self.note("현장 준비 후 주행 방향 또는 제자리 회전 각도를 확인하세요")
        elif was_route:
            self.fps.setText("영상 대기")
            self.frame_num.setText("프레임 —")
            self.client.forget_video()
        if page == 1:
            self.ui.commandTable.setPlainText("\n".join(self.log))
        self.render(self.client.data)

    def consult(self):
        from .advice import Advice
        d = self.destination
        if self.advice or self.tabs.currentIndex()!=2 or not d.can_consult():
            return
        popup = self.advice = Advice(self,d)
        def closed(code):
            self.advice = None
            if code and popup.selection:
                d.select_suggestion(*popup.selection)
            popup.deleteLater()
        popup.finished.connect(closed)
        popup.open()

    def stop(self):
        if self.tabs.currentIndex() == 2:
            self.destination.stop()
        else:
            self.client.stop()

    def route_status(self):
        if self.tabs.currentIndex() != 2:
            return
        d, u = self.destination, self.ui
        fresh = d.fresh()
        pivot = d.data.get("pivot_only")
        u.appSubtitle.setText(d.title+("   ·   제자리 회전" if pivot else "   ·   목적지 주행"))
        self.network.setText(("회전 연결" if pivot else "경로 연결") if fresh else "연결 대기")
        self.network.setStyleSheet("background:#dff5eb;color:#087254" if fresh
                                   else "background:#fff3dc;color:#885012")
        u.startBtn.setText("현장 제어" if d.live else "모터 미사용")
        u.startBtn.setEnabled(False)
        self.ai.setEnabled(d.can_consult())
        if self.advice and not d.can_consult():
            self.advice.reject()
        u.midBtn.setEnabled(bool(d.data))
        live = bool(d.data.get("onboard"))
        self.fps.setText(("전방 인식" if live else "기록 위치") if fresh else "연결 대기")
        self.frame_num.setText(d.location)
        self.run_id.setText(("목표   %d°" % d.angle.value()) if pivot else
                            "목표   "+LABELS[d.current_goal()])

    def note(self, text):
        line = datetime.now().strftime("%H:%M:%S") + "    " + text
        self.log.appendleft(line)
        self.message.setText(line)
        if self.tabs.currentIndex():
            self.ui.commandTable.setPlainText("\n".join(self.log))

    def present(self, image, token, number):
        if self.tabs.currentIndex() == 2:
            return
        self.preview.show_frame(image, token)
        if not self.last_id:
            print("Camera received", number, image.width(), image.height(), flush=True)
        self.last_id = number
        self.samples.append(monotonic())
        self.frame_num.setText("프레임  " + str(number))
        if len(self.samples) > 1:
            fps = (len(self.samples)-1) / max(.001, self.samples[-1]-self.samples[0])
            self.fps.setText("실시간   %.1f fps" % fps)
        else:
            self.fps.setText("실시간")

    def clear_video(self):
        self.samples.clear()
        if self.tabs.currentIndex() == 2:
            self.preview.show_frame(None, None)
            return
        if self.client.active and self.preview.image is not None:
            self.preview.freeze()
            self.fps.setText("재연결 중")
        else:
            self.preview.show_frame(None, None)
            self.fps.setText("영상 대기")
            self.frame_num.setText("프레임 —")

    def claim(self):
        self.client.command("RELEASE" if self.client.data.get("owner") else "CLAIM")

    def toggle_run(self):
        if self.client.data.get("state", {}).get("run_id"):
            self.client.command("END_RUN")
        else:
            self.client.command("OPEN_RUN", environment="mat")

    def proceed(self):
        state = self.client.data.get("state", {}).get("state")
        if state == "MANUAL_READY":
            self.client.release(neutral=True)
        elif state == "AUTO_READY":
            self.client.command("START_AUTO")
        elif state in ("LINK_LOST", "BLOCKED", "FAULT"):
            self.client.command("RESET")

    def render(self, data):
        c, u = self.client, self.ui
        if self.tabs.currentIndex() == 2:
            self.route_status()
            return
        online = data.get("current", False)
        s = data.get("state", {}) if online else {}
        if not self.reported and online and c.frame and data.get("video_id") is not None:
            self.reported = True
            print("Qt display confirmed", data["video_id"], flush=True)
        storage = data.get("storage", {})
        self.cloud.setText(sync_text(storage))
        name = s.get("state", "OFFLINE")
        owner = bool(online and data["owner"])
        pending = bool(c.stop_id or data.get("stop_pending"))
        valid = bool(online and c.active and data.get("seen") and not pending and not data["pending"])
        enabled = bool(valid and owner and data["enabled"])
        zero = online and data["zero_confirmed"] and not pending
        opened = bool(s.get("run_id"))
        if name != self.state_name:
            self.state_name = name
            self.note(STATES.get(name, "상태 미확인"))
            print("AGV", name, flush=True)
        self.network.setText("연결됨" if online else "연결 끊김")
        self.network.setStyleSheet("background:#dff5eb;color:#087254" if online
                                   else "background:#ffe6e3;color:#ab3937")
        self.mode.setText(STATES.get(name, "상태 미확인"))
        self.output.setText("정지 확인 중" if pending else "모의 출력 0 확인" if zero else
                            "모의 출력" if name in ("AUTO_ACTIVE", "MANUAL_ACTIVE") else "출력 미확인")
        self.run_id.setText("작업  " + s["run_id"][:8] if opened else "작업 없음")
        sample = data.get("returned_pwm") if online and not pending else None
        for i, (val, bar) in enumerate(self.tracks):
            v = sample[i] if sample is not None else (0. if zero else None)
            val.setText("%+.0f%%" % (100*v) if v else "0%" if v == 0 else "—")
            bar.setValue(round(100*abs(v or 0)))
        u.startBtn.setText("제어권 반납" if owner else "제어권 받기")
        u.startBtn.setEnabled(valid and (owner or bool(zero and not s.get("session_id"))))
        self.run.setText("작업 종료" if opened else "작업 시작")
        self.run.setEnabled(enabled and bool(opened or (storage.get("can_open") and name == "STANDBY")))
        ready = bool(enabled and opened and storage.get("opened") and name in
                     {"STANDBY","AUTO_READY","MANUAL_READY","MANUAL_ACTIVE","AUTO_ACTIVE","AUTO_ACQUIRE"})
        self.auto.setEnabled(ready and s.get("mode") != "AUTO")
        self.manual.setEnabled(ready and s.get("mode") != "MANUAL")
        self.auto.setChecked(s.get("mode") == "AUTO")
        self.manual.setChecked(s.get("mode") == "MANUAL")
        reset = name in ("LINK_LOST", "BLOCKED", "FAULT")
        manual = s.get("mode") == "MANUAL"
        self.action.setText("상태 복구" if reset else "중립 확인 완료" if manual and data.get("armed")
                            else "중립 확인" if manual else "자동 주행 시작")
        self.action.setEnabled(bool(enabled and ((reset and zero) or (ready and c.frame and (
            name == "AUTO_READY" or (name == "MANUAL_READY" and not data["armed"]))))))
        armed = bool(c.can_move() and data.get("armed"))
        for button in self.directions:
            button.setEnabled(armed)
        u.midBtn.setEnabled(bool(c.key))
        self.hint.setText("AGV 연결을 확인하세요" if not online else "정지를 다시 눌러 출력을 확인하세요"
                          if pending and not data.get("stop_pending") and "stop" not in c.busy
                          else "정지 응답을 기다리는 중입니다" if pending
                          else "제어권을 먼저 받으세요" if not owner else "상태 복구 후 계속하세요" if reset
                          else "작업을 시작한 뒤 주행 모드를 선택하세요" if not opened else "작업 시작 기록 확인 중"
                          if not storage.get("opened") else "영상 수신을 기다리는 중입니다" if not c.frame and name in ("MANUAL_READY", "AUTO_READY")
                          else "원하는 방향 버튼을 길게 누르세요" if armed
                          else "중립 응답을 기다리는 중입니다" if manual and c.neutral
                          else "방향 버튼에서 손을 떼고 중립을 확인하세요" if manual else "주행 모드를 선택하세요"
                          if name == "STANDBY" else "주행선을 따라 이동 중입니다" if name == "AUTO_ACTIVE"
                          else STATES.get(name, "상태 미확인"))

    def changeEvent(self, event):
        super().changeEvent(event)
        if hasattr(self, "client") and event.type() == event.Type.ActivationChange:
            self.client.activate(self.isActiveWindow() and self.isVisible())
            if (hasattr(self, "destination") and self.destination.busy()
                    and not self.isActiveWindow()):
                self.destination.stop()

    def stopped(self):
        if self.need_close:
            self.closing = True
            QTimer.singleShot(0, self.close)

    def closeEvent(self, event):
        if self.advice:
            self.advice.reject()
        self.destination.shutdown()
        if self.client.data.get("owner") and not self.closing:
            event.ignore()
            if not self.need_close:
                self.need_close = True
                self.client.stop()
                QTimer.singleShot(1800, self.stopped)
            return
        self.client.timer.stop()
        if self.client.key:
            self.client.action("close", "CLOSE")
        super().closeEvent(event)


STYLE = """
QWidget { color:#202b3c; font-family:'NanumGothic','DejaVu Sans'; font-size:14px; }
QMainWindow, #centralwidget { background:#f3f5f9; }
#appTitle { font-size:19px; font-weight:bold; color:#18253a; }
#appSubtitle { font-size:12px; font-weight:bold; color:#617191; }
#commandPanel,#sensingPanel { background:white; border:1px solid #dce2ed; border-radius:12px; }
#mode { font-weight:bold; font-size:21px; color:#162746; }
#badge { border-radius:10px; font-size:13px; font-weight:bold; padding:5px 9px; }
#sensingTitle,#number { font-size:15px; font-weight:bold; }
#caption,#message,#hint,#output { color:#596b84; font-size:13px; }
#output { color:#3156a4; font-weight:bold; }
QPushButton { border-radius:8px; min-height:39px; border:1px solid #c7d1e1; background:white; font-weight:bold; padding:0 6px; }
QPushButton:checked { background:#dce7ff; border-color:#6686c9; color:#204785; }
QPushButton#primary { background:#3156a4; color:white; border:0; }
QPushButton:disabled, QPushButton#primary:disabled { background:#f1f4f9; color:#8190a7; border:1px solid #e2e7ef; }
QPushButton:checked:disabled { background:#dae7ff; color:#204785; border-color:#9ab4ec; }
QPushButton:pressed,QPushButton#primary:pressed { background:#152f60; color:white; }
#midBtn { background:#c73741; color:white; font-size:21px; border:0; }
#midBtn:pressed { background:#8d1c28; }
QProgressBar { border:0; background:#e7edf6; border-radius:3px; }
QProgressBar::chunk { background:#3156a4; border-radius:3px; }
QPlainTextEdit { border:0; background:#f3f5f9; font-size:13px; padding:6px; }
"""
