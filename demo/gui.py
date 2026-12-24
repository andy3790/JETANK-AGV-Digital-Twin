"""Local desktop menu. The player never creates an HTTP server or a live session."""
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from PySide6.QtCore import Qt, QThread, QTimer, QProcess
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QShortcut, QKeySequence
from PySide6.QtWidgets import (QApplication, QWidget, QHBoxLayout, QVBoxLayout, QPushButton,
                               QComboBox, QLabel, QMessageBox, QProgressBar, QDialog, QFileDialog)

from agv_system.panel_preview.console import Console, load_fonts
from agv_system.panel_preview.model import Drive, SCENE, SYNTHETIC
from agv_system.panel_preview.paint import font
from . import blender
from .board import Board
from .playback import DEFAULT, DIRECTIONS, RATES, Lap, prepare, observations, finish

STYLE = """
QWidget#player, QDialog { background: #eef3fa; }
QLabel { color: #536985; }
QLabel#brand { color: #152541; font-size: 22px; font-weight: bold; }
QLabel#mark { color: white; background: #245ee9; border-radius: 11px; font-size: 21px; font-weight: bold; }
QLabel#badge { color: #225ed8; background: #e1eaff; border-radius: 8px; padding: 5px 10px; }
QLabel#status { color: #1e395c; font-weight: bold; }
QPushButton,QComboBox { color: #183153; background: white; border: 1px solid #d4deed;
  border-radius: 9px; padding: 8px 15px; font-weight: bold; }
QPushButton:hover,QComboBox:hover { background: #e0ebfc; }
QPushButton#primary { color: white; background: #245ee9; border-color: #245ee9; }
QPushButton#primary:hover { background: #1746b2; }
QPushButton:disabled,QComboBox:disabled { color: #899ab1; background: #e5ebf5; border-color: #dce6f2; }
QPushButton:focus, QComboBox:focus { border-color: #5d85e5; }
QComboBox::drop-down { border: none; width: 20px; }
QComboBox QAbstractItemView { color: #183153; background: white; }
QProgressBar { background: #d7e0ee; border: none; border-radius: 3px; }
QProgressBar::chunk { background: #245ee9; border-radius: 3px; }
"""


def button(title, handler, primary=False):
    b = QPushButton(title)
    if primary:
        b.setObjectName("primary")
    b.setCursor(Qt.PointingHandCursor)
    b.clicked.connect(handler)
    return b


def label(text, name=""):
    w = QLabel(text)
    w.setObjectName(name)
    w.setTextFormat(Qt.PlainText)
    return w


class Choice(QComboBox):
    def paintEvent(self, event):
        super().paintEvent(event)
        with QPainter(self) as painter:
            painter.setRenderHint(QPainter.Antialiasing)
            painter.setPen(QPen(QColor("#6380a4"), 2, Qt.SolidLine, Qt.RoundCap))
            x, y = self.width()-17, self.height()//2
            painter.drawLine(x-4, y-2, x, y+2)
            painter.drawLine(x, y+2, x+4, y-2)


class Job(QThread):
    """Run one finite operation, leaving the Qt event loop responsive."""
    def __init__(self, fn, *args):
        super().__init__()
        self.fn, self.args = fn, args
        self.error = None

    def run(self):
        try:
            self.value = self.fn(*self.args)
        except Exception as error:
            self.error = str(error) or type(error).__name__


class Player(QWidget):
    def __init__(self, root=DEFAULT):
        super().__init__()
        load_fonts()
        self.setObjectName("player")
        self.setFont(font(14, False))
        self.setStyleSheet(STYLE)
        self.setWindowTitle("JETANK   |   관측 지도 재생   ·   장치 미연결")
        available = QApplication.primaryScreen().availableGeometry()
        self.resize(min(1080, available.width()-40), min(740, available.height()-64))
        self.setMinimumSize(840, 590)
        self.root = Path(root).resolve()
        self.index = self.job = self.panel = self.lap = None
        self.anchor = 0.
        self.layout_ui()
        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.PreciseTimer)
        self.timer.timeout.connect(self.tick)
        self.shortcut = QShortcut(QKeySequence("Space"), self)
        self.shortcut.activated.connect(self.play.click)
        self.work(prepare, self.root)

    def layout_ui(self):
        main = QVBoxLayout(self)
        main.setContentsMargins(20, 14, 20, 15)
        main.setSpacing(12)
        top = QHBoxLayout()
        top.setSpacing(9)
        mark = label("J", "mark")
        mark.setFixedSize(38, 38)
        mark.setAlignment(Qt.AlignCenter)
        top.addWidget(mark)
        top.addWidget(label("JETANK", "brand"))
        top.addWidget(label("합성 기록  ·  오프라인", "badge"))
        top.addStretch()
        self.explore = button("조작 체험", self.preview)
        self.explore.setToolTip("모의 조작 화면에서 기록 기반 근사 이동을 체험합니다.")
        top.addWidget(self.explore)
        top.addWidget(button("Blender 실험", self.blender_dialog))
        top.addWidget(button("종료", self.close))
        main.addLayout(top)
        self.board = Board()
        main.addWidget(self.board, 1)
        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(6)
        main.addWidget(self.progress)
        row = QHBoxLayout()
        self.play = button("재생", self.toggle, True)
        self.play.setMinimumWidth(106)
        self.play.setToolTip("재생 또는 일시정지 (Space)")
        self.restart = button("처음부터", self.rewind)
        self.clock = label("00.0 / 00.0 초", "status")
        self.clock.setAlignment(Qt.AlignCenter)
        self.clock.setMinimumWidth(126)
        self.direction = Choice()
        self.direction.addItems(["반시계 방향", "시계 방향"])
        self.direction.setAccessibleName("주행 방향")
        self.direction.setMinimumWidth(133)
        self.direction.currentIndexChanged.connect(self.reset)
        self.speed = Choice()
        self.speed.addItems([f"{v:g} 배속" for v in RATES])
        self.speed.setCurrentIndex(1)
        self.speed.currentIndexChanged.connect(self.set_rate)
        self.speed.setAccessibleName("재생 속도")
        self.speed.setMinimumWidth(100)
        self.before = button("보정 전 보기", self.compare)
        for w in (self.play, self.restart, self.clock):
            row.addWidget(w)
        row.addStretch()
        for w in (self.before, self.direction, self.speed):
            row.addWidget(w)
        main.addLayout(row)
        self.note = label("합성 자료를 확인하고 있습니다.")
        main.addWidget(self.note)
        self.before.hide()
        self.progress.setValue(0)

    def work(self, fn, *args):
        for w in (self.play, self.restart, self.direction, self.speed, self.explore):
            w.setEnabled(False)
        self.job = Job(fn, *args)
        self.job.finished.connect(self.completed)
        self.job.start()

    def completed(self):
        job, self.job = self.job, None
        if job is None:  # Window closed while the completion signal was queued.
            return
        if job.error:
            self.failure(job.error)
            return
        if job.fn is prepare:
            self.index = job.value
            self.reset()
        else:
            self.lap.result = job.value
            self.board.corrected = bool(job.value.tile)
            self.before.setVisible(self.board.corrected)
            self.controls()
            self.refresh()

    def failure(self, reason):
        self.timer.stop()
        if self.lap:
            self.lap.close()
        self.board.message = "자료를 불러올 수 없습니다"
        self.board.lap = self.lap = None
        self.board.update()
        for w in (self.play, self.direction, self.speed, self.explore, self.restart):
            w.setEnabled(False)
        self.note.setText("예제 폴더를 확인하세요. 기존 자료는 유지됩니다.")
        QMessageBox.warning(self, "합성 예제 확인", str(reason) +
                            "\n새 폴더에 python -m demo.generate --output 폴더명 으로 생성하고 "
                            "python -m demo --data 폴더명 으로 열 수 있습니다.")

    def reset(self):
        self.timer.stop()
        if self.lap:
            self.lap.close()
        direction = DIRECTIONS[self.direction.currentIndex()]
        try:
            self.lap = Lap(self.root, direction, self.index)
            with ZipFile(self.root / ("synthetic-"+direction+".zip")) as archive:
                self.board.still = QImage.fromData(archive.read("frames/00000000.png"), "PNG")
        except Exception as error:
            self.failure(error)
            return
        self.lap.rate = RATES[self.speed.currentIndex()]
        self.board.lap = self.lap
        self.board.corrected = False
        self.board.message = "빈 지도에서 출발합니다"
        self.before.hide()
        self.progress.setRange(0, len(self.lap.times))
        self.controls()
        self.refresh()

    def controls(self):
        for w in (self.play, self.restart, self.direction, self.speed, self.explore):
            w.setEnabled(True)
        self.play.setText("다시 재생" if self.lap.ended else "일시정지" if self.lap.playing else
                          "이어 재생" if self.lap.frame >= 0 else "재생")

    def rewind(self):
        self.reset()
        if self.lap:
            self.toggle()

    def set_rate(self, value):
        if self.lap:
            if self.lap.playing:
                self.tick()
            if self.lap:
                self.lap.rate = RATES[value]

    def pause(self):
        if self.lap and self.lap.playing:
            self.timer.stop()
            self.lap.playing = False
            self.controls()
            self.refresh()

    def toggle(self):
        if self.lap.playing:
            self.pause()
            return
        if self.lap.ended:
            self.reset()
            if not self.lap:
                return
        self.lap.playing = True
        self.anchor = time.monotonic()
        self.controls()
        self.timer.start(6)
        self.tick()

    def tick(self):
        now = time.monotonic()
        elapsed, self.anchor = now-self.anchor, now
        lap = self.lap
        try:
            if lap and lap.advance(elapsed):
                self.refresh()
                if lap.ended:
                    self.timer.stop()
                    self.play.setText("보정 중")
                    self.note.setText("한 바퀴를 마쳤습니다. 처음과 마지막에 관측한 바닥을 맞추는 중입니다.")
                    self.work(finish, lap.tile.samples, lap.direction, set(observations(lap.tile)))
        except Exception as error:
            self.failure(error)

    def compare(self):
        self.board.corrected = not self.board.corrected
        self.refresh()

    def refresh(self):
        lap = self.lap
        self.progress.setValue(lap.frame+1)
        current = lap.times[max(0, lap.frame)]
        self.clock.setText(f"{current:04.1f}  /  {lap.times[-1]:.1f} 초")
        note = "Space  재생 · 일시정지     |     방향을 바꾸면 지도를 비웁니다.     |     조작 체험은 기록 기반 근사 이동입니다."
        if lap.result:
            result = lap.result
            if result.tile:
                self.before.setText("보정 전 보기" if self.board.corrected else "보정 후 보기")
                note = (f"한 바퀴 보정 완료     |     시작·종료 위치 간격  {result.before:.2f} → "
                        f"{result.after:.2f} px     |     {result.method}     |     합성 지도 기준")
            else:
                note = f"루프 보정 보류  ({result.status})     |     기존 관측 지도를 유지했습니다."
        self.note.setText(note)
        self.board.update()

    def preview(self):
        self.pause()
        if not SYNTHETIC or SCENE.parent.resolve() != self.root:
            QMessageBox.warning(self, "예제 확인", "현재 재생 자료와 조작 체험 폴더가 다릅니다.")
            return
        panel = Console(model=Drive())
        panel.setWindowTitle("JETANK   |   조작 체험   ·   합성 기록 기반 근사 이동   ·   차량 미연결")
        panel.exit_title = "재생 화면으로 돌아가기"
        panel.exit_question = "조작 체험을 종료하고 재생 화면으로 돌아갈까요?"
        panel.setWindowModality(Qt.ApplicationModal)
        panel.setAttribute(Qt.WA_DeleteOnClose)
        panel.destroyed.connect(self.resume_menu)
        panel.tell("합성 기록 기반 근사 이동 · 실차 통신 없음")
        self.panel = panel
        panel.show()

    def resume_menu(self):
        self.panel = None
        self.show()
        self.activateWindow()

    def blender_dialog(self):
        self.pause()
        lab = Lab(self)
        lab.exec()
        lab.deleteLater()

    def closeEvent(self, event):
        self.timer.stop()
        if self.job:
            self.job.finished.disconnect(self.completed)
            self.job.wait()
            self.job = None
        if self.lap:
            self.lap.close()
        event.accept()


class Lab(QDialog):
    """Optional Blender lab. Keep model and simulator imports outside startup."""
    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle("Blender 실험")
        self.setMinimumWidth(510)
        layout = QVBoxLayout(self)
        layout.setSpacing(15)
        self.exe = blender.installed()
        layout.addWidget(label("가상 코스와 모델 비교", "brand"))
        info = ("Blender  ·  "+str(Path(self.exe).parent.name) if self.exe else
                "Blender를 찾지 못했습니다. 설치 후 PJT8_BLENDER를 확인하세요.")
        layout.addWidget(label(info))
        self.open = button("가상 코스 열기", self.course)
        self.run = button("두 모델 선택 후 비교", self.start)
        self.open.setEnabled(bool(self.exe))
        self.run.setEnabled(bool(self.exe))
        layout.addWidget(self.open)
        layout.addWidget(label("별도 Blender 창에서 가상 트랙과 AGV를 살펴봅니다."))
        layout.addWidget(self.run)
        self.info = label("ONNX Runtime과 직접 준비한 road.onnx, combined.onnx가 필요합니다.\n"
                          "같은 가상 영상 세 장에 대한 두 모델의 도로 출력을 비교합니다.")
        self.info.setWordWrap(True)
        self.info.setMinimumHeight(90)
        layout.addWidget(self.info)
        self.back = button("돌아가기", self.reject)
        layout.addWidget(self.back)
        self.process = None

    def course(self):
        try:
            blender.open_course(self.exe)
        except OSError as exc:
            self.info.setText(str(exc))

    def start(self):
        from importlib.util import find_spec
        if not find_spec("onnxruntime"):
            self.info.setText("ONNX Runtime 설치가 필요합니다.\nrequirements/r12-check.txt 환경에서 실행하세요.")
            return
        models = []
        for name in ("road.onnx", "combined.onnx"):
            path, _ = QFileDialog.getOpenFileName(self, name+" 선택", "", "ONNX (*.onnx)")
            if not path:
                return
            models.append(path)
        self.begin(models)

    def begin(self, models):
        self.models = models
        self.work = TemporaryDirectory(prefix="jetank-course-")
        self.process = QProcess(self)
        self.process.setProcessChannelMode(QProcess.MergedChannels)
        self.process.setWorkingDirectory(str(blender.ROOT/"virtual_track"))
        self.process.finished.connect(self.rendered)
        self.process.errorOccurred.connect(self.failed)
        self.open.setEnabled(False)
        self.run.setEnabled(False)
        self.back.setText("비교 취소")
        self.info.setText("가상 코스에서 정상 주행, 방향 오차, 장애물 장면을 렌더링하고 있습니다.")
        args = blender.command(self.exe, self.work.name)
        self.process.start(args[0], args[1:])

    def failed(self, error):
        if error == QProcess.FailedToStart:
            self.rendered(1)

    def rendered(self, code, *_):
        if not self.process:
            return
        try:
            if code:
                raise ValueError("Blender 실행을 확인하세요.")
            rows = blender.compare(Path(self.work.name), *self.models)
            results = ["장면      R12 조향   /   결합 조향     ·     도로 점수 최대 차이"]
            for name, r in zip(("정상", "방향", "장애물"), rows):
                results.append(f"{name}      {r['road']:.4f}   /   {r['combined']:.4f}     ·     {r['route_delta']:.6g}")
            self.info.setText("\n".join(results))
        except Exception as error:
            self.info.setText("비교 실패\n"+str(error)[:200])
        finally:
            self.process.deleteLater()
            self.process = None
            self.work.cleanup()
            self.open.setEnabled(True)
            self.run.setEnabled(True)
            self.back.setText("돌아가기")

    def reject(self):
        if self.process:
            self.process.blockSignals(True)
            self.process.kill()
            self.process.waitForFinished()
            self.work.cleanup()
            self.process = None
        super().reject()
