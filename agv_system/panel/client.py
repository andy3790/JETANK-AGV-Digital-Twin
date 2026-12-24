"""Qt event-loop client of 4B. No MQTT client, publisher queue or direct GPIO."""
import json
from time import monotonic

from PySide6.QtCore import QObject, QTimer, QUrl, Signal
from PySide6.QtGui import QImage
from PySide6.QtNetwork import QNetworkAccessManager, QNetworkRequest

from .ko import feedback


class Client(QObject):
    state = Signal(dict)
    image = Signal(QImage, str, int)
    observation = Signal(int, float, bytes)
    event = Signal(str)
    clear = Signal()
    stopped = Signal()

    def __init__(self, port=8074):
        super().__init__()
        self.base = "http://127.0.0.1:" + str(port)
        self.network = QNetworkAccessManager(self)
        self.busy = set()
        self.key = self.frame = self.painting = self.context = None
        self.data = {}
        self.active = self.focused = False
        self.focus = self.seq = self.generation = 0
        self.video_generation = 0
        self.last_state = self.last_frame = 0.
        self.held = self.stop_id = self.last_ack = None
        self.neutral = False
        self.pad_speed = None
        self.field_session = ""
        self.echo_tick = self.manual_tick = None
        self.retry = 0.
        self.timer = QTimer(self)
        self.timer.setInterval(25)
        self.timer.timeout.connect(self.poll)
        self.timer.start()

    def request(self, lane, path, callback, data=None):
        if lane in self.busy:
            return False
        req = QNetworkRequest(QUrl(self.base + "/api/" + path))
        req.setTransferTimeout(750)
        if self.field_session:
            req.setRawHeader(b"X-Jetank-Field", self.field_session.encode("ascii"))
        if self.key:
            req.setRawHeader(b"X-Jetank-Screen", self.key.encode())
        self.busy.add(lane)
        generation = self.generation
        video_generation = self.video_generation
        if data is None:
            reply = self.network.get(req)
        else:
            req.setRawHeader(b"Origin", self.base.encode())
            req.setRawHeader(b"Content-Type", b"application/json")
            reply = self.network.post(req, json.dumps(data).encode())

        def finish():
            reply.deleteLater()
            if generation != self.generation:
                return
            self.busy.discard(lane)
            if lane in ("video", "display") and video_generation != self.video_generation:
                return
            code = reply.attribute(QNetworkRequest.HttpStatusCodeAttribute)
            raw = bytes(reply.readAll())
            try:
                result = json.loads(raw) if raw and (path != "video" or code != 200) else {}
            except (ValueError, UnicodeError):
                code, result = None, {}
            if code not in (200, 201, 204):
                if path in ("state", "screen") or (path == "video" and code == 403):
                    self.offline()
                elif lane == "focus":
                    self.focused = False
                elif lane in ("move", "release", "neutral", "display", "video"):
                    if self.held or lane in ("move", "release"):
                        self.stop()
                    self.forget_video()
                elif lane != "echo":
                    self.event.emit(feedback(lane.upper(), "UNCONFIRMED"))
                return
            callback(raw, reply) if path == "video" else callback(result)
        reply.finished.connect(finish)
        return True

    def forget_video(self):
        self.video_generation += 1
        self.neutral = False
        self.frame = self.painting = self.held = None
        self.last_frame = 0.
        self.clear.emit()

    def offline(self):
        self.generation += 1
        self.busy.clear()
        self.key = self.context = self.echo_tick = None
        self.focused = False
        self.forget_video()
        self.data = {}
        self.state.emit({})
        self.retry = monotonic() + .5

    def opened(self, reply):
        self.key = reply["screen"]
        self.focused = False

    def activate(self, active):
        if active == self.active:
            return
        self.active = active
        self.focus += 1
        self.focused = False
        if not active and self.data.get("owner"):
            self.stop()
        self.forget_video()
        self.poll()

    def action(self, lane, op, callback=lambda _: None, **extra):
        if not self.key:
            return False
        body = dict(op=op, focus=self.focus, seen=self.data.get("seen"))
        body.update(extra)
        return self.request(lane, "action", callback, body)

    def poll(self):
        now = monotonic()
        if not self.key:
            if now >= self.retry:
                self.request("screen", "screen", self.opened, {})
            return
        if not self.focused:
            number = self.focus
            def applied(_):
                if number == self.focus:
                    self.focused = True
            self.action("focus", "FOCUS", applied, active=self.active)
        self.request("state", "state", self.snapshot)
        if self.data and now - self.last_state > .35:
            if self.held:
                self.stop()
            self.forget_video()
            self.data = {}
            self.state.emit({})
        if not (self.active and self.focused and self.data.get("current")):
            return
        if self.last_frame and now - self.last_frame >= .300:
            if self.held:
                self.stop()
            self.forget_video()
        if not self.painting and "display" not in self.busy:
            self.request("video", "video", self.video)

    def snapshot(self, data):
        s = data.get("state", {})
        context = (s.get("boot_id"), s.get("connection_id"), s.get("session_id"),
                   s.get("drive_epoch"), data.get("owner")) if data["current"] else None
        if context != self.context:
            if not context or not self.context or self.context[:3] != context[:3]:
                self.echo_tick = None
            self.context = context
            self.forget_video()
            self.manual_tick = None
        self.last_state, self.data = monotonic(), data
        if self.stop_id and self.stop_id in data["stop_confirmed"] and data["zero_confirmed"]:
            self.stop_id = None
            self.event.emit("정지 · 모터 정지 응답 확인" if self.field_session else "정지 · 모의 출력 0 확인")
            self.stopped.emit()
        # Echo the freshly observed tick without waiting for another timer cycle.
        if (self.active and self.focused and data["current"] and data["owner"] and data["seen"]
                and not self.stop_id and not data["stop_pending"]):
            if self.held:
                self.move()
            elif (self.neutral and s.get("state") == "MANUAL_READY" and self.can_move()
                  and data["tick"] != self.manual_tick and not self.painting):
                self.release(neutral=True)
            if (not self.stop_id and data["tick"] != self.echo_tick
                    and self.action("echo", "ECHO")):
                self.echo_tick = data["tick"]
        if data["requests"]:
            req = data["requests"][-1]
            ack = (req["id"], req["result"])
            if ack != self.last_ack:
                self.last_ack = ack
                self.event.emit(feedback(req["op"], req["result"], req["reason"]))
        self.state.emit(data)

    def video(self, raw, reply):
        if not raw or not self.active or not self.focused or not self.context:
            return
        token = bytes(reply.rawHeader("X-Frame-Token")).decode("ascii")
        number = bytes(reply.rawHeader("X-Frame-Id"))
        image = QImage.fromData(raw, "JPEG")
        if token and number.isdigit() and image.size().toTuple() == (224, 224):
            self.painting = token
            self.image.emit(image, token, int(number))
            stamp = bytes(reply.rawHeader("X-Capture-Ms"))
            if stamp.isdigit():
                self.observation.emit(int(number), int(stamp) / 1000., raw)

    def painted(self, token):
        if self.painting != token or not self.active:
            return
        if self.busy.intersection(("move", "release", "neutral")):
            # Let the service finish checking the previous displayed token first.
            QTimer.singleShot(5, lambda: self.painted(token))
            return
        def confirmed(_):
            if self.painting == token:
                self.painting = None
                self.frame = token
                self.last_frame = monotonic()
                if self.held:
                    self.move()
                elif self.neutral and self.can_move():
                    self.release(neutral=True)
        self.action("display", "DISPLAY", confirmed, frame=token)

    def command(self, op, **fields):
        if (self.active and self.focused and self.data.get("seen") and not self.stop_id
                and not self.data.get("stop_pending") and not self.data.get("pending")):
            return self.action("command", op, **fields)

    def stop(self):
        self.neutral = False
        self.held = None
        if not self.key or "stop" in self.busy:
            return
        self.stop_id = "unconfirmed"
        self.event.emit("모터 정지 응답 대기 중" if self.field_session else "정지 · 모의 출력 0 확인 중")
        self.action("stop", "STOP", lambda r: setattr(self, "stop_id", r["id"]))

    def can_move(self):
        return (self.active and self.focused and self.frame and self.data.get("enabled")
                and self.data.get("owner") and self.data.get("seen") and not self.stop_id
                and self.data.get("storage", {}).get("opened") and not self.data.get("pending")
                and monotonic() - self.last_frame < .27
                and self.data["state"].get("mode") == "MANUAL")

    def press(self, direction):
        if self.can_move() and self.data.get("armed") and not self.held:
            self.neutral = False
            self.held = direction
            self.move()

    def move(self):
        if not self.can_move():
            self.stop()
            return
        if not self.data.get("armed"):
            # A neutral may expire before the first press reaches the AGV.
            # Cancel the hold like a button-up. A rejected release still
            # triggers STOP and rearming never replays the press.
            if self.data["state"].get("state") == "MANUAL_READY" and self.held:
                self.release()
                self.event.emit("수동 입력 만료 · 버튼을 놓고 다시 눌러 주세요.")
            else:
                self.stop()
            return
        if self.painting or "display" in self.busy or self.manual_tick == self.data["tick"]:
            return
        self.seq += 1
        extra = {} if self.pad_speed is None else {"max_pwm": self.pad_speed}
        if self.action("move", "MANUAL", frame=self.frame, seq=self.seq, down=True,
                       direction=self.held, **extra):
            self.manual_tick = self.data["tick"]

    def release(self, neutral=False):
        if not self.held and not neutral:
            return
        if self.held:
            neutral = False
        self.held = None
        self.neutral = neutral
        if neutral and (self.painting or self.busy.intersection(("neutral", "release"))
                        or self.manual_tick == self.data.get("tick")):
            return
        self.seq += 1
        # DISPLAY may already have reached the server, with its reply still in
        # flight. Never delay the release waiting for the frame acknowledgement.
        pending = self.painting if not neutral and "display" in self.busy else None
        lane = "neutral" if neutral else "release"
        if not self.can_move() or not self.action(lane, "MANUAL", frame=self.frame,
                                                  releasing_frame=pending, seq=self.seq, down=False):
            if not neutral:
                self.stop()
        else:
            self.manual_tick = self.data["tick"]
