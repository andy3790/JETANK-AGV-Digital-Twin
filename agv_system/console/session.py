"""Serialize browser input and the 3A service without doing network or disk IO."""
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from threading import RLock

from agv_system.edge import monotonic_ms
from agv_system.transport import ControlServer, new_id
from agv_system.video import DisplayTracker

FRAME_MS = 300
STORE_MS = 1250
TELEMETRY_MS = 700
MODES = {"STANDBY", "MANUAL_READY", "MANUAL_ACTIVE",
         "AUTO_READY", "AUTO_ACQUIRE", "AUTO_ACTIVE"}
STOPPED = {"STANDBY", "BLOCKED", "LINK_LOST", "STOP_LOCKED", "FAULT"}


@dataclass(frozen=True)
class Roles:
    operate: bool = True
    stop: bool = True
    unlock: bool = False


@dataclass(frozen=True)
class DestinationRequest:
    request_id: str
    destination_id: str
    boot_id: str
    connection_id: str
    session_id: str
    run_id: str
    environment_id: str
    map_version: str
    state_rev: int
    drive_epoch: int


@dataclass
class Screen:
    handle: str
    touched: int
    focus: int = -1
    active: bool = False
    seen: OrderedDict = field(default_factory=OrderedDict)
    frames: OrderedDict = field(default_factory=OrderedDict)
    display: DisplayTracker | None = None
    displayed_token: str | None = None
    displayed_at_source: int = 0
    context: tuple | None = None
    manual_context: tuple | None = None
    neutral_sent: tuple | None = None
    manual_live: bool = False
    request_ids: OrderedDict = field(default_factory=OrderedDict)


@dataclass(frozen=True)
class StopCheck:
    id: str
    state_floor: int
    link_generation: int


def label(value):
    if not isinstance(value, str) or not value.strip() or len(value.encode()) > 128:
        raise ValueError("식별자를 확인하세요")
    return value.strip()


class Console:
    def __init__(self, *, roles=Roles(), max_pwm=None, source="로컬 제어", destination=None,
                 clock=monotonic_ms):
        if max_pwm is not None and (type(max_pwm) not in (float, int) or not 0 < max_pwm <= 1):
            raise ValueError("invalid configured PWM ceiling")
        self.roles, self.max_pwm, self.source = roles, max_pwm, source
        self.destination = destination
        self.clock = clock
        self.control = ControlServer(clock)
        self.lock = RLock()
        self.screens = {}
        self.latest_frame = None
        self.link_online = False
        self.last_confirmed = None
        self.last_run = None
        self.telemetry_ms = None
        self.last_agv_store = None
        self.store = None
        self.storage_error = None
        self.pending = None
        self.state_serial = 0
        self.link_generation = 0
        self.stop_checks = {}
        self.stop_cause = None
        self.confirmed_stops = OrderedDict()
        self.monitor = self.control.open_screen()

    def link(self, online):
        with self.lock:
            self.link_generation += 1
            self.confirmed_stops.clear()
            self.stop_cause = None
            self.link_online = online
            (self.control.connected if online else self.control.disconnected)()
            self.latest_frame = self.telemetry_ms = self.store = None
            for screen in self.screens.values():
                self._clear_view(screen)

    def receive(self, packet):
        with self.lock:
            accepted = self.control.receive(packet)
            if accepted and packet.name == "event":
                event = self.control.events[-1]
                if event.get("type") == "STOPPING" and isinstance(event.get("reason"), str):
                    self.stop_cause = (event["boot_id"], event.get("drive_epoch"), event["reason"])
            if accepted and packet.name == "status/state":
                self.state_serial += 1
                self.last_confirmed = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
                state = self.control.last_state
                if state["run_id"]:
                    self.last_run = state["run_id"]
            if accepted and packet.name == "telemetry":
                self.telemetry_ms = self.clock()
                stats = self.control.telemetry.get("storage")
                if isinstance(stats, dict):
                    self.last_agv_store = stats
            return accepted

    def offer_video(self, frame):
        with self.lock:
            self.latest_frame = (self.clock(), frame)

    def open_screen(self):
        with self.lock:
            self._expire()
            if len(self.screens) >= 16:
                raise PermissionError("운영 화면 연결 한도")
            handle = self.control.open_screen(operate=self.roles.operate,
                                              stop=self.roles.stop, unlock=self.roles.unlock)
            key = new_id()
            self.screens[key] = Screen(handle, self.clock())
            return key

    def _screen(self, key):
        screen = self.screens.get(key)
        if screen is None:
            raise PermissionError("화면 연결이 만료되었습니다")
        screen.touched = self.clock()
        return screen

    @staticmethod
    def _clear_view(screen):
        screen.seen.clear()
        screen.frames.clear()
        screen.display = screen.displayed_token = screen.context = None
        screen.manual_context = screen.neutral_sent = None
        screen.manual_live = False

    def _expire(self):
        now = self.clock()
        for key, screen in tuple(self.screens.items()):
            if now - screen.touched >= 30_000:
                self.control.close_screen(screen.handle)
                del self.screens[key]

    def close_screens(self):
        with self.lock:
            for screen in self.screens.values():
                self.control.close_screen(screen.handle)
            self.screens.clear()

    def _current(self, view):
        return view["current"] and self.clock() - view["last_state_ms"] < 1600

    def _view(self, screen):
        view = self.control.view(screen.handle)
        seen = view["seen"]
        state = view["state"]
        key = (seen.boot_id, seen.connection_id, state["session_id"], view["owner"]) if (
            self._current(view)) else None
        if key != screen.context:
            self._clear_view(screen)
            screen.context = key
            if key and screen.active:
                screen.display = DisplayTracker(key[0], clock=self.clock)
        if key and screen.active:
            epoch = (seen.session_id, seen.drive_epoch)
            if epoch != screen.manual_context:
                screen.manual_context = epoch
                screen.neutral_sent = None
                screen.manual_live = False
        return view

    def _seen(self, screen, token, limit):
        entry = screen.seen.get(token) if isinstance(token, str) else None
        if not entry or self.clock() - entry[0] >= limit:
            raise PermissionError("화면 확인이 만료되었습니다")
        return entry[1]

    @staticmethod
    def _remember(entries, key, value, limit):
        entries[key] = value
        while len(entries) > limit:
            entries.popitem(last=False)

    def _fresh_video(self, screen):
        if (screen.display and screen.context
                and self.clock() - screen.displayed_at_source < FRAME_MS):
            return screen.display.view_frame_id(screen.context[0])
        return None

    def _storage_context(self, view):
        if not self._current(view):
            return None
        s = view["state"]
        return (s["boot_id"], s["connection_id"], s["run_id"], s.get("environment_id"),
                s.get("map_version"), self.last_run)

    def storage_context(self):
        with self.lock:
            return self._storage_context(self.control.view(self.monitor))

    def storage_status(self, context, stats, *, opened=False, error=None):
        with self.lock:
            self.storage_error = error
            if stats is not None:
                self.store = (self.clock(), context, stats, opened)
            elif self.store is not None:
                self.store = (self.store[0], None, self.store[2], False)

    def _storage_view(self, view):
        context = self._storage_context(view)
        telem = self.control.telemetry
        agv = telem.get("storage") if telem else None
        if not isinstance(agv, dict):
            agv = None
        agv_ok = bool(context and agv and self.telemetry_ms is not None
                      and self.clock() - self.telemetry_ms < TELEMETRY_MS
                      and agv.get("active_run_id") == context[2])
        current = bool(context and self.store and context == self.store[1]
                       and self.clock() - self.store[0] < STORE_MS
                       and self.store[2].get("reconciled") and not self.storage_error)
        rpi = self.store[2] if self.store else None
        return dict(rpi=rpi, rpi_current=current, agv=agv or self.last_agv_store, agv_current=agv_ok,
                    can_open=bool(current and agv_ok and rpi["can_open_run"]
                                  and agv.get("can_open_run") is True),
                    opened=bool(current and self.store[3]), error=self.storage_error)

    def _pending(self):
        if self.pending:
            cid, since = self.pending
            result = self.control.acks.get(cid, {}).get("result", "WAITING")
            if result in {"WAITING", "ACCEPTED"} and self.clock() - since < 2500:
                return cid
            self.pending = None
        return None

    def _check_stops(self, view):
        if not self.stop_checks or not self._current(view) or not view["zero_confirmed"]:
            return
        s = view["state"]
        context = s["boot_id"], s["connection_id"]
        for op, check in tuple(self.stop_checks.items()):
            ack = self.control.acks.get(check.id)
            if (check.link_generation == self.link_generation
                    and ack and ack["result"] == "APPLIED" and self.state_serial > check.state_floor
                    and (ack["boot_id"], ack["connection_id"]) == context
                    and s["state_rev"] >= ack["state_rev"] and s["drive_epoch"] >= ack["drive_epoch"]
                    and s["state"] in STOPPED and not s.get("pending_mode") and not s.get("mission_id")
                    and (op == "STOP" or "STOP_LOCKED" in s.get("inhibits", ()))):
                self._remember(self.confirmed_stops, check.id, (context, s["drive_epoch"]), 16)
                del self.stop_checks[op]
        if not self.stop_checks:
            for screen in self.screens.values():
                screen.seen.clear()

    def snapshot(self, key):
        with self.lock:
            screen = self._screen(key)
            v = self._view(screen)
            self._check_stops(v)
            now = self.clock()
            current = self._current(v)
            seen = v["seen"] if current and screen.active and not self.stop_checks else None
            if seen:
                self._remember(screen.seen, seen.token, (now, seen), 16)
            s = v["state"] or {}
            t = self.control.telemetry
            pwm_lifetime = t.get("pwm_valid_for_ms", TELEMETRY_MS) if t else 0
            pwm_current = bool(current and t and self.telemetry_ms is not None
                               and now - self.telemetry_ms < TELEMETRY_MS
                               and t["state_rev"] == s["state_rev"]
                               and t.get("pwm_state_rev", t["state_rev"]) == s["state_rev"]
                               and t.get("pwm_drive_epoch", s["drive_epoch"]) == s["drive_epoch"]
                               and type(pwm_lifetime) is int and now - self.telemetry_ms < pwm_lifetime)
            stop_check = self.stop_checks.get("LOCK_STOP") or self.stop_checks.get("STOP")
            zero_confirmed = current and v["zero_confirmed"] and not stop_check
            stop_confirmed = [cid for cid, (context, epoch) in self.confirmed_stops.items()
                              if zero_confirmed and s["state"] in STOPPED
                              and context == (s["boot_id"], s["connection_id"])
                              and epoch == s["drive_epoch"]]
            requests = []
            for cid, (op, at) in screen.request_ids.items():
                ack = self.control.acks.get(cid, {})
                result = ack.get("result", "WAITING")
                if result in {"WAITING", "ACCEPTED"} and now - at >= 2500:
                    result = "UNCONFIRMED"
                requests.append(dict(id=cid, op=op, result=result, reason=ack.get("reason")))
            neutral = screen.neutral_sent
            armed = bool(current and neutral and s.get("manual_armed")
                         and s["last_manual_seq"] >= neutral[0] and v["seen"].tick_id > neutral[1])
            shown = self._fresh_video(screen)
            cause = self.stop_cause
            reason = (cause[2] if current and cause and
                      cause[:2] == (s["boot_id"], s["drive_epoch"]) else None)
            return dict(source=self.source, current=current, transport=self.link_online,
                        stop_reason=reason,
                        state=s, seen=seen.token if seen else None, tick=seen.tick_id if seen else None,
                        owner=current and v["owner"], enabled=current and v["enabled"] and not stop_check,
                        zero_confirmed=zero_confirmed, stop_confirmed=stop_confirmed,
                        stop_pending=stop_check.id if stop_check else v["stop_pending"],
                        lock_pending=(self.stop_checks["LOCK_STOP"].id if "LOCK_STOP" in self.stop_checks
                                      else v["lock_pending"]),
                        last_confirmed=self.last_confirmed, video_id=shown, armed=armed,
                        requested_pwm=t.get("requested_pwm") if pwm_current else None,
                        returned_pwm=t.get("returned_pwm") if pwm_current else None,
                        storage=self._storage_view(v), requests=requests, pending=bool(self._pending()),
                        roles=vars(self.roles), auto_configured=self.max_pwm is not None,
                        destination_available=self.destination is not None)

    def video(self, key):
        with self.lock:
            screen = self._screen(key)
            self._view(screen)
            if not screen.display or not self.latest_frame:
                return None
            arrived, frame = self.latest_frame
            # Preserve time spent in the shared latest slot for the display watchdog.
            now = self.clock()
            if now - arrived >= FRAME_MS:
                return None
            copy = replace(frame)
            if not screen.display.receive(copy):
                return None
            token = new_id()
            self._remember(screen.frames, token, (arrived, copy), 8)
            return token, copy

    def _shown(self, screen, token):
        entry = screen.frames.pop(token, None)
        if (not entry or not screen.display or self.clock() - entry[0] >= FRAME_MS
                or not screen.display.mark_displayed(entry[1])):
            raise PermissionError("영상 표시 확인이 만료되었습니다")
        screen.displayed_token = token
        screen.frames = OrderedDict((key, value) for key, value in screen.frames.items()
                                    if value[1].stamp.frame_id > entry[1].stamp.frame_id)
        # Keep only metadata for the confirmed frame after releasing its JPEG.
        screen.displayed_at_source = entry[0]

    def _speed(self, data):
        value = data.get("max_pwm", self.max_pwm)
        if (self.max_pwm is None or type(value) not in (int, float)
                or not 0 < value <= self.max_pwm):
            raise ValueError("설정된 속도 범위를 확인하세요")
        return value

    def _manual(self, screen, seen, data, *, releasing=False):
        frame_id = self._fresh_video(screen)
        down = data.get("down")
        # Only a live button-up may refer to a newer DISPLAY whose reply is
        # still in flight. The token must already be confirmed by this screen.
        pending_release = (releasing and down is False and screen.manual_live
                           and screen.displayed_token is not None
                           and screen.displayed_token == data.get("releasing_frame"))
        if frame_id is None or (screen.displayed_token != data.get("frame") and not pending_release):
            raise PermissionError("최신 표시 영상이 필요합니다")
        seq = data.get("seq")
        if type(down) is not bool or type(seq) is not int or seq <= 0:
            raise ValueError("잘못된 수동 입력")
        direction = data.get("direction")
        pad = down and "max_pwm" in data
        if down and direction not in ("left", "right", "forward") and not (pad and direction == "back"):
            raise ValueError("잘못된 방향")
        steering = {"left": .55, "right": -.55, "forward": 0}.get(direction if down else "forward")
        if down and (not screen.neutral_sent or seen.last_manual_seq < screen.neutral_sent[0]
                     or seen.tick_id <= screen.neutral_sent[1]):
            raise PermissionError("중립 응답 후 새로 누르세요")
        extra = {"mock_motion": direction} if pad else {}
        wire_seq = self.control.manual(screen.handle, seen, deadman=down,
                                       throttle=self._speed(data) if pad else .5 if down else 0,
                                       steering=0 if pad else steering,
                                       view_frame_id=frame_id, input_seq=seq, **extra)
        if wire_seq is not None:
            if not down and (screen.neutral_sent is None or screen.manual_live):
                screen.neutral_sent = (wire_seq, seen.tick_id)
            screen.manual_live = down
        elif releasing:
            raise PermissionError("수동 해제 입력 순서 확인 실패")

    def _remember_request(self, screen, cid, op):
        self._remember(screen.request_ids, cid, (op, self.clock()), 8)
        return {"id": cid}

    def _stop(self, screen, *, lock=False, reason="OPERATOR_STOP"):
        cid = self.control.stop(screen.handle, lock=lock, reason=reason)
        op = "LOCK_STOP" if lock else "STOP"
        if lock:
            self.stop_checks.pop("STOP", None)
        self.stop_checks[op] = StopCheck(cid, self.state_serial, self.link_generation)
        for operator in self.screens.values():
            operator.seen.clear()
            operator.neutral_sent = None
            operator.manual_live = False
        self.pending = None
        return self._remember_request(screen, cid, op)

    def action(self, key, data):
        request = None
        with self.lock:
            screen = self._screen(key)
            op = data.get("op")
            if not isinstance(op, str):
                raise ValueError("요청 형식을 확인하세요")
            if op == "CLOSE":
                self.control.close_screen(screen.handle)
                del self.screens[key]
                return {}
            if op in {"STOP", "LOCK_STOP"}:
                return self._stop(screen, lock=op == "LOCK_STOP")
            view = self._view(screen)
            self._check_stops(view)
            state = view["state"] or {}
            if op == "FOCUS":
                number, active = data.get("focus"), data.get("active")
                if type(number) is not int or type(active) is not bool:
                    raise ValueError("화면 활성 번호를 확인하세요")
                if number <= screen.focus:
                    return {}
                if not active and view["owner"] and state.get("mode") == "MANUAL" and not self.stop_checks:
                    try:
                        seen = self._seen(screen, data.get("seen"), 150)
                        self._manual(screen, seen, data | {"down": False}, releasing=True)
                    except (PermissionError, ValueError):
                        pass
                    if self.link_online and not view["stop_pending"]:
                        self._stop(screen, reason="GUI_INACTIVE")
                screen.focus, screen.active = number, active
                self._clear_view(screen)
                return {}
            if (not screen.active or type(data.get("focus")) is not int
                    or data["focus"] != screen.focus or not self._current(view)):
                raise PermissionError("활성 화면의 최신 AGV 상태가 필요합니다")
            if op == "DISPLAY":
                token = data.get("frame")
                if not isinstance(token, str):
                    raise ValueError("영상 토큰을 확인하세요")
                self._shown(screen, token)
                return {}
            if self.stop_checks:
                raise PermissionError("정지 결과를 확인 중입니다")
            seen = self._seen(screen, data.get("seen"), {"ECHO": 250, "MANUAL": 150}.get(op, 500))
            if op == "ECHO":
                self.control.echo(screen.handle, seen)
                return {}
            storage = self._storage_view(view)
            if op == "MANUAL":
                if not storage["opened"] and data.get("down") is not False:
                    raise PermissionError("작업 시작 기록을 확인 중입니다")
                if data.get("down") is False and screen.manual_live:
                    try:
                        self._manual(screen, seen, data, releasing=True)
                    except (PermissionError, ValueError):
                        return self._stop(screen, reason="MANUAL_RELEASE_UNCONFIRMED")
                else:
                    self._manual(screen, seen, data)
                return {}
            if op == "DESTINATION":
                if not (self.destination and view["enabled"] and view["zero_confirmed"]
                        and storage["opened"] and state["state"] in {"STANDBY", "AUTO_READY"}
                        and seen.state_rev == state["state_rev"] and seen.drive_epoch == state["drive_epoch"]
                        and seen.run_id == state["run_id"] and state.get("map_version")):
                    raise PermissionError("목적지 요청 연결 또는 지도·정지·운영권 확인이 필요합니다")
                request = DestinationRequest(new_id(), label(data.get("destination")), seen.boot_id,
                                             seen.connection_id, seen.session_id, seen.run_id,
                                             state["environment_id"], state["map_version"],
                                             seen.state_rev, seen.drive_epoch)
            else:
                if self._pending() and op != "RELEASE":
                    raise PermissionError("이전 명령의 AGV 응답을 확인 중입니다")
                if op == "CLAIM":
                    cid = self.control.claim(screen.handle, seen)
                else:
                    cid = self._command(screen, seen, op, data, state, storage)
                self.pending = cid, self.clock()
                return self._remember_request(screen, cid, op)
        return {"id": request.request_id, "destination": self.destination(request)}

    def _command(self, screen, seen, op, data, state, storage):
        fields = {}
        if op == "OPEN_RUN":
            if not storage["can_open"] or state["state"] != "STANDBY" or state["run_id"]:
                raise PermissionError("작업 경계 또는 양쪽 저장소를 확인 중입니다")
            version = data.get("map")
            fields = dict(run_id=new_id(), environment_id=label(data.get("environment")),
                          map_version=label(version) if version else None)
        elif op == "SET_MODE":
            if not storage["opened"] or state["state"] not in MODES:
                raise PermissionError("작업 시작 기록 또는 모드를 확인하세요")
            if data.get("mode") not in ("AUTO", "MANUAL"):
                raise ValueError("모드를 확인하세요")
            fields = dict(mode=data["mode"])
        elif op == "START_AUTO":
            if state["state"] != "AUTO_READY" or not storage["opened"] or self.max_pwm is None:
                raise PermissionError("자동 준비와 작업 기록을 먼저 확인하세요")
            fields = dict(task="FOLLOW_LINE", mission_id=new_id(), loss_policy="STOP",
                          max_pwm=self._speed(data))
        elif op == "RESET":
            fields = dict(confirm_unlock=data.get("unlock") is True)
        elif op not in {"END_RUN", "RELEASE"}:
            raise ValueError("지원하지 않는 요청")
        return self.control.command(screen.handle, seen, op, **fields)

    def outgoing(self):
        with self.lock:
            self._expire()
            if self.stop_checks:
                self._check_stops(self.control.view(self.monitor))
            for screen in self.screens.values():
                view = self._view(screen)
                state = view["state"] or {}
                if (self.roles.stop and self._current(view) and view["owner"]
                        and not self.stop_checks and not view["stop_pending"] and state.get("mode") == "MANUAL"
                        and (screen.displayed_token or screen.manual_live
                             or state["state"] == "MANUAL_ACTIVE")
                        and self._fresh_video(screen) is None):
                    if (state["state"] == "MANUAL_READY" and view["zero_confirmed"]
                            and not screen.manual_live):
                        # No press is in flight. Keep the selected mode, but
                        # require a new display and a fresh neutral before input.
                        screen.displayed_token = screen.neutral_sent = None
                    else:
                        self._stop(screen, reason="VIDEO_STALE")
            packets = self.control.outgoing()
            self.control.events.clear()  # Live state is never replaced by event history.
            return packets
