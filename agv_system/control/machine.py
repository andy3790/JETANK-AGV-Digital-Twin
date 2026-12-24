"""Single-writer AGV FSM. No wall clock, IO, worker or hardware dependencies."""

import json

from .api import (
    Ack, BootReport, ChecksPassed, Connected, Disconnected, Fault, Input,
    LockResult, LockWrite, Message, Observation, Obstacle, Permit, Record,
    Result, State as S, Status, StopReply, StopRequest, Tick, VerifiedMockSegment,
    ViewFrame,
)
from .protocol import identifier, pwm, uint, validate, validate_mock


INHIBITS = (S.FAULT, S.STOP_LOCKED, S.LINK_LOST, S.BLOCKED)
MOVING = (S.AUTO_ACTIVE, S.AUTO_LOCAL, S.MANUAL_ACTIVE)
AUTO = (S.AUTO_ACQUIRE, S.AUTO_ACTIVE, S.AUTO_LOCAL)
TICK_MS, HISTORY_MS = 50, 1000
CONTROL_MS, ECHO_MS, SESSION_MS = 500, 250, 500
MANUAL_MS, CAMERA_MS, VIEW_MS, OUTPUT_MS = 150, 200, 300, 180
ACQUIRE_MS, STOP_MS = 2000, 300


class Controller:
    """Call step once per simultaneous input batch, and periodically without input."""

    def __init__(self, boot_id: str, *, mock_max_pwm: float | None = None,
                 require_view: bool = True, mock_pad: bool = False,
                 mock_segment: VerifiedMockSegment | None = None):
        if (not identifier(boot_id) or type(require_view) is not bool
                or (mock_max_pwm is not None and not pwm(mock_max_pwm))):
            raise ValueError("invalid controller configuration")
        validate_mock(mock_segment)
        self._boot = boot_id
        self._limit = mock_max_pwm
        self._mock_pad = mock_pad is True
        self._require_view = require_view
        self._segment = mock_segment
        self._now = 0
        self._state = S.BOOT
        self._rev = self._epoch = 0
        self._inhibits = set()
        self._boot_reported = False
        self._zero = self._checked = self._lock_known = False
        self._stop = self._write = self._pending = self._pending_mode = None
        self._mode_until = self._neutral_until = 0
        self._stop_ids = set()
        self._write_seq = self._event_seq = 0
        self._seen = {}
        self._last_command = None

        self._conn = self._session = self._echo = self._lost_connection = None
        self._session_until = 0
        self._connections, self._sessions = set(), set()
        self._ticks, self._views = {}, {}
        self._latest_view_id = self._latest_camera_ms = -1
        self._tick_id = 0
        self._run = self._environment = self._map = None
        self._runs, self._missions = set(), set()
        self._mission = self._arrival = None
        self._mission_until = None
        self._permit = None
        self._armed = False
        self._manual_seq = self._manual_tick = 0
        self._frame = self._capture = -1
        self._streak = 0
        self._collision = "NOT_AVAILABLE"
        self._local_until = self._handover_until = 0

    def step(self, now_ms: int, *events: Input) -> Result:
        if not uint(now_ms) or now_ms < self._now:
            raise ValueError("AGV time must be nondecreasing integer milliseconds")
        self._now = now_ms
        self._acks, self._records, self._drops = [], [], []
        self._ticks = {k: t for k, t in self._ticks.items() if now_ms - t < HISTORY_MS}
        self._views = {k: t for k, t in self._views.items() if now_ms - t < VIEW_MS}
        # Stop and inhibit inputs precede loss-policy selection and all motion.
        # A reply cannot acknowledge a request created in the same batch.
        old_stop, old_write = self._stop, self._write
        for e in events:
            if isinstance(e, BootReport) and not self._boot_reported:
                self._startup(e)

        # Classify negative observations in the *incoming* epoch. An epoch change
        # from a simultaneous STOP or disconnect must not mask a known hazard.
        hazards, inputs = [], []
        arrival = None
        for e in events:
            if isinstance(e, Observation) and not self._observation_error(e):
                hazard = self._hazard(e)
                if hazard:
                    hazards.append(hazard)
                    continue
                if self._state in MOVING and e.arrived_checkpoint_id is not None:
                    arrival = e
                    continue
            elif isinstance(e, Obstacle) and self._state not in (S.BOOT, S.STANDBY):
                hazards.append(("OBSTACLE", S.BLOCKED))
            elif isinstance(e, Fault):
                hazards.append((e.reason, S.FAULT))
            if isinstance(e, (Observation, Message)):
                inputs.append(e)
        for reason, cause in hazards:
            self._halt(reason, cause)
        for e in events:
            if isinstance(e, Message) and e.topic == "cmd/stop":
                self._message(e)

        self._expire_motion()
        if arrival and self._state in MOVING:
            self._observe(arrival)
        for e in events:
            if isinstance(e, Disconnected) and e.connection_id == self._conn and self._conn:
                self._disconnect()
            elif isinstance(e, Connected):
                self._connect(e.connection_id)
        if self._session and now_ms >= self._session_until:
            self._lose_session("ECHO_TIMEOUT")
        if self._stop and now_ms >= self._stop.deadline_ms:
            self._stop_failed()
        for e in events:
            if isinstance(e, StopReply):
                if old_stop and self._stop == old_stop and e.stop_id == old_stop.stop_id:
                    self._stop_reply(e)
                else:
                    self._drops.append("STALE_STOP")
            elif isinstance(e, LockResult):
                if old_write and self._write == old_write and e.request_id == old_write.request_id:
                    self._lock_result(e.ok is True)
                else:
                    self._drops.append("STALE_LOCK")
            elif isinstance(e, ViewFrame):
                self._view(e)
            elif (isinstance(e, ChecksPassed) and not hazards
                  and self._state in INHIBITS and self._zero):
                self._checked = True

        for e in inputs:
            if isinstance(e, Message) and e.topic != "cmd/stop":
                self._message(e)
            elif isinstance(e, Observation):
                self._observe(e)
        tick = None
        if self._conn and now_ms - self._ticks.get(self._tick_id, -TICK_MS) >= TICK_MS:
            self._tick_id += 1
            self._ticks[self._tick_id] = now_ms
            tick = Tick(self._boot, self._conn, self._tick_id, self._rev, self._epoch)
        return Result(self._status(), self._permit, self._stop, self._write, tick,
                      tuple(self._acks), tuple(self._records), tuple(self._drops))

    def _status(self):
        local = self._state == S.AUTO_LOCAL
        remote = self._echo is not None
        link = "ONLINE" if remote else "RECONCILING" if self._conn else "LOST"
        if not self._conn or (S.LINK_LOST in self._inhibits and self._lost_connection == self._conn
                              and not self._session):
            link = "LOST"
        capabilities = ()
        if self._limit is not None:
            capabilities = ("MANUAL_FORWARD", "FOLLOW_LINE")
            if self._segment:
                capabilities += ("TO_CHECKPOINT",)
        m = self._mission or {}
        return Status(
            boot_id=self._boot, connection_id=self._conn, session_id=self._session,
            state=self._state, state_rev=self._rev, drive_epoch=self._epoch,
            mode=self._state.mode, pending_mode=self._pending_mode, run_id=self._run,
            environment_id=self._environment, map_version=self._map,
            mission_id=m.get("mission_id"), segment_id=m.get("segment_id"),
            loss_policy=m.get("loss_policy", "STOP"), link_state=link,
            authority="LOCAL" if local else "REMOTE" if remote else "NONE",
            link_ok=remote, remaining_local_ms=max(0, self._local_until - self._now) if local else 0,
            manual_armed=self._armed, last_manual_seq=self._manual_seq,
            inhibits=tuple(i.value for i in INHIBITS if i in self._inhibits),
            motor_output="ZERO_CONFIRMED" if self._zero else "UNKNOWN",
            capabilities=capabilities, collision_state=self._collision,
            last_command_id=self._last_command,
        )

    def _record(self, kind, reason, *, run_id=None):
        self._event_seq += 1
        self._records.append(Record(
            f"{self._boot}:event:{self._event_seq}", self._boot, run_id or self._run,
            self._environment, self._map, (self._mission or {}).get("mission_id"),
            self._rev, self._epoch, kind, reason, self._now,
        ))

    def _change(self, state, reason):
        self._state = state
        self._rev += 1
        self._record(state.value, reason)

    def _new_epoch(self):
        self._epoch += 1
        self._permit = None
        self._armed = False
        self._manual_seq = self._streak = 0
        self._manual_tick = self._tick_id
        self._collision = "NOT_AVAILABLE"
        self._since = self._now

    def _startup(self, report):
        self._boot_reported = True
        self._lock_known = type(report.locked) is bool
        self._zero = report.zero_confirmed is True and not self._stop
        if report.interrupted_run_id:
            self._runs.add(report.interrupted_run_id)
            self._record("INTERRUPTED", "RESTART", run_id=report.interrupted_run_id)
        if report.locked is True:
            self._inhibits.add(S.STOP_LOCKED)
        if not self._lock_known or report.zero_confirmed is not True or report.checks_ok is not True:
            self._inhibits.add(S.FAULT)
        if self._stop:
            # A boot report cannot substitute for the pending stop's own reply.
            return
        if not self._zero:
            self._halt("BOOT_ZERO_UNKNOWN", S.FAULT)
        else:
            self._change(self._target(), "BOOT_CHECK" if self._lock_known else "LOCK_UNREADABLE")

    def _connect(self, connection):
        if not identifier(connection) or connection in self._connections:
            self._drops.append("BAD_CONNECTION")
            return
        if self._conn:
            self._disconnect()
        self._connections.add(connection)
        self._conn = connection
        self._rev += 1

    def _disconnect(self):
        self._ticks.clear()
        self._conn = None
        self._rev += 1
        if self._session:
            self._lose_session("DISCONNECTED")

    def _lose_session(self, reason):
        echo = self._echo
        self._lost_connection = self._conn
        self._session = self._echo = None
        self._rev += 1
        if (self._state == S.AUTO_ACTIVE and self._permit and self._segment
                and self._mission["loss_policy"] == "TO_CHECKPOINT"
                and self._collision == "CLEAR" and self._now < self._permit.expires_ms):
            until = min(self._mission_until, echo + self._mission["max_silence_ms"])
            self._local_until = until - self._segment.braking_ms
            if self._now < self._local_until:
                self._handover_until = self._permit.expires_ms
                self._new_epoch()
                self._change(S.AUTO_LOCAL, reason)
                return
        self._halt(reason, S.LINK_LOST)

    def _expire_motion(self):
        now = self._now
        if self._state == S.MANUAL_READY and now >= self._neutral_until:
            self._armed = False
        if self._state == S.AUTO_ACQUIRE and now >= self._since + ACQUIRE_MS:
            self._halt("TRACK_NOT_ACQUIRED", S.BLOCKED)
        if self._mission and self._state in AUTO and self._mission_until is not None:
            if now >= self._mission_until - self._segment.braking_ms:
                self._halt("MISSION_TIMEOUT", S.BLOCKED)
        if self._state == S.AUTO_LOCAL:
            if now >= self._local_until:
                self._halt("LOCAL_TIMEOUT")
            elif not self._permit and now >= self._handover_until:
                self._halt("HANDOVER_EXPIRED", S.BLOCKED)
        if self._permit and now >= self._permit.expires_ms:
            if self._state == S.MANUAL_ACTIVE:
                self._halt("INPUT_EXPIRED", mode="MANUAL")
            elif now >= min(self._capture + CAMERA_MS, self._permit.issued_ms + OUTPUT_MS):
                self._halt("OBSERVATION_EXPIRED", S.BLOCKED)
            elif self._echo is not None and now < self._session_until:
                # A later echo cannot extend a grant capped by the previous echo.
                self._halt("OUTPUT_EXPIRED", S.BLOCKED)

    # STOPPING is a barrier shared by stop commands, mode changes and faults.
    def _target(self):
        idle = S.STANDBY if self._boot_reported else S.BOOT
        return next((i for i in INHIBITS if i in self._inhibits), idle)

    def _inhibit(self, state, reason):
        self._checked = False
        if state not in self._inhibits:
            self._inhibits.add(state)
            self._rev += 1
        self._record("INHIBIT", reason)

    def _halt(self, reason, inhibit=None, *, mode=None, arrival=False, cancel=False):
        if self._state == S.AUTO_LOCAL:
            self._inhibit(S.LINK_LOST, reason)
        if inhibit:
            self._inhibit(inhibit, reason)
            # A recurring obstacle invalidates the check, but zero is still confirmed.
            # An in-flight unlock must still be cancelled and superseded below.
            if (inhibit == S.BLOCKED and self._state in INHIBITS
                    and self._zero and not self._pending):
                return
        self._checked = False
        if self._pending and self._pending[0] == "RESET":
            # Supersede an in-flight unlock with a newer durable lock.
            self._persist(True)
        if self._mission:
            if arrival:
                self._arrival = reason
            else:
                self._end_mission("CANCELLED" if cancel else "ABORTED", reason)
        if self._stop:
            if self._pending_mode:
                self._pending_mode = None
                self._rev += 1
            self._finish_pending(False, reason)
            return
        self._pending_mode = mode
        self._zero = False
        self._new_epoch()
        self._stop = StopRequest(f"{self._boot}:stop:{self._epoch}", self._epoch,
                                 self._now, self._now + STOP_MS)
        self._change(S.STOPPING, reason)
        self._finish_pending(False, reason)

    def _end_mission(self, outcome, reason):
        self._record(outcome, reason)
        self._rev += 1
        self._mission = self._arrival = None

    def _stop_failed(self):
        self._stop = self._pending_mode = None
        self._zero = False
        self._inhibit(S.FAULT, "STOP_UNCONFIRMED")
        if self._mission:
            self._end_mission("ABORTED", "STOP_UNCONFIRMED")
        self._change(S.FAULT, "STOP_UNCONFIRMED")
        self._finish_pending(False, "STOP_UNCONFIRMED")
        self._finish_stops(False, "STOP_UNCONFIRMED")

    def _stop_reply(self, e):
        if e.result == "failed":
            self._stop_failed()
            return
        if e.result != "stop_returned" and not (e.result == "already_stopped" and e.verified is True):
            self._drops.append("UNVERIFIED_STOP")
            return
        self._stop = None
        self._zero = True
        mode, self._pending_mode = self._pending_mode, None
        target = self._target()
        abort_reason = None
        if mode and target == S.STANDBY:
            if self._echo is None or not self._run or self._now >= self._session_until:
                self._inhibit(S.LINK_LOST, "BAD_SESSION")
                target = self._target()
                abort_reason = "BAD_SESSION"
            elif self._pending and self._now >= self._mode_until:
                abort_reason = "STALE_TICK"
            else:
                self._new_epoch()
                target = S(mode + "_READY")
        if self._arrival:
            outcome = "COMPLETED" if self._segment.is_destination else "ABORTED"
            self._end_mission(outcome, self._arrival)
        self._change(target, "ZERO_CONFIRMED")
        if abort_reason:
            self._finish_pending(False, abort_reason)
        elif self._pending:
            op, _ = self._pending
            if op == "END_RUN":
                self._record("RUN_ENDED", "ZERO_CONFIRMED")
                self._run = self._environment = self._map = None
                self._rev += 1
            elif op == "RELEASE":
                self._session = self._echo = None
                self._rev += 1
            self._finish_pending(True)
        if not self._write:
            self._finish_stops(True)

    def _persist(self, locked):
        self._write_seq += 1
        self._write = LockWrite(f"{self._boot}:lock:{self._write_seq}", locked)

    def _lock_result(self, ok):
        locked, self._write = self._write.locked, None
        self._lock_known = ok
        if not ok:
            self._inhibit(S.FAULT, "LOCK_STORAGE_FAILED")
            if not self._stop:
                self._change(S.FAULT, "LOCK_STORAGE_FAILED")
            self._finish_pending(False, "LOCK_STORAGE_FAILED")
            self._finish_stops(False, "LOCK_STORAGE_FAILED")
            return
        self._record("LOCK_STORED" if locked else "LOCK_CLEARED", "OK")
        if not locked:
            self._reset()
            self._finish_pending(True)
        elif not self._stop:
            self._finish_stops(self._zero, "OK" if self._zero else "STOP_UNCONFIRMED")

    def _reset(self):
        self._checked = False
        self._inhibits.clear()
        self._change(S.STANDBY, "RESET")

    # Only discrete commands have cached acknowledgements.
    def _ack(self, cid, result, reason="OK", *, cache=True):
        ack = Ack(self._boot, self._conn, self._session, cid, result, reason,
                  self._state, self._rev, self._epoch)
        self._acks.append(ack)
        if cache:
            self._seen[cid] = self._seen[cid][0], ack

    def _accept(self, data):
        self._pending = data["op"], data["command_id"]
        self._ack(data["command_id"], "ACCEPTED")

    def _finish_pending(self, ok, reason="OK"):
        if self._pending:
            _, cid = self._pending
            self._pending = None
            self._ack(cid, "APPLIED" if ok else "ABORTED", reason)

    def _finish_stops(self, ok, reason="OK"):
        for cid in sorted(self._stop_ids):
            self._ack(cid, "APPLIED" if ok else "ABORTED", reason)
        self._stop_ids.clear()

    def _message(self, message):
        topic, data = message.topic, message.payload
        if message.retained is not False:
            self._drops.append("RETAINED")
            return
        error = validate(topic, data)
        cid = data.get("command_id") if type(data) is dict else None
        discrete = topic in ("cmd/stop", "cmd/control") and identifier(cid)
        if error:
            if discrete:
                self._ack(cid, "REJECTED", error, cache=False)
            else:
                self._drops.append(error)
            return
        if discrete:
            body = json.dumps(data, sort_keys=True, separators=(",", ":"))
            if cid in self._seen:
                previous, ack = self._seen[cid]
                if body == previous:
                    self._acks.append(ack)
                else:
                    self._ack(cid, "REJECTED", "ID_CONFLICT", cache=False)
                return
            self._seen[cid] = body, None
            if topic == "cmd/stop":
                lock = data["op"] == "LOCK_STOP"
                self._last_command = cid
                self._halt(data["reason"], S.STOP_LOCKED if lock else None, cancel=not lock)
                if lock and not self._write:
                    self._persist(True)
                self._stop_ids.add(cid)
                self._ack(cid, "ACCEPTED")
                return

        claim = data.get("op") == "CLAIM"
        tick = data["tick_id"]
        issued = self._ticks.get(tick)
        age_limit = {"link/echo": ECHO_MS, "cmd/manual": MANUAL_MS}.get(topic, CONTROL_MS)
        if (data["boot_id"] != self._boot or data["connection_id"] != self._conn
                or (not claim and data["session_id"] != self._session)):
            error = "BAD_SESSION"
        elif issued is None or self._now - issued >= age_limit:
            error = "STALE_TICK"
        elif topic == "link/echo":
            if self._echo is not None and issued <= self._echo:
                error = "STALE_TICK"
            else:
                self._echo = issued
                self._session_until = issued + SESSION_MS
        elif topic == "cmd/manual":
            error = self._manual(data, issued)
        elif data["expected_rev"] != self._rev:
            error = "REV_MISMATCH"
        else:
            error = self._control(data)
        if error:
            if discrete:
                self._ack(cid, "REJECTED", error)
            else:
                self._drops.append(error)
        elif discrete:
            self._last_command = cid

    def _control(self, d):
        op, sid = d["op"], d["session_id"]
        if self._stop or self._pending or self._write:
            return "BUSY"
        if op == "CLAIM":
            if self._session or sid in self._sessions:
                return "BAD_SESSION"
            if not self._boot_reported or self._state in MOVING:
                return "WRONG_STATE"
            if not self._zero:
                return "STOP_UNCONFIRMED"
            self._session = sid
            self._sessions.add(sid)
            self._session_until = self._now + SESSION_MS
            self._rev += 1
        elif self._echo is None and op != "RELEASE":
            return "BAD_SESSION"
        elif op == "OPEN_RUN":
            if self._state != S.STANDBY or self._run or d["run_id"] in self._runs:
                return "WRONG_STATE"
            self._run = d["run_id"]
            self._runs.add(self._run)
            self._environment = d["environment_id"]
            self._map = d["map_version"]
            self._rev += 1
            self._record("RUN_OPENED", "OK")
        elif op == "RESET":
            if self._state not in INHIBITS:
                return "WRONG_STATE"
            if not self._zero:
                return "STOP_UNCONFIRMED"
            if not self._checked or not self._lock_known:
                return "CHECK_REQUIRED"
            if S.STOP_LOCKED in self._inhibits:
                if not d.get("confirm_unlock"):
                    return "UNLOCK_REQUIRED"
                self._persist(False)
                self._accept(d)
                return
            self._reset()
        elif op != "RELEASE" and d["run_id"] != self._run:
            return "BAD_RUN"
        elif op in ("END_RUN", "RELEASE"):
            self._halt(op, cancel=True)
            self._accept(d)
            return
        elif op == "SET_MODE":
            mode = d["mode"]
            if mode not in ("AUTO", "MANUAL"):
                return "BAD_PAYLOAD"
            if self._state in INHIBITS or self._state in (S.BOOT, S.AUTO_LOCAL):
                return "WRONG_STATE"
            if self._limit is None:
                return "UNSUPPORTED_CAPABILITY"
            if self._state.mode != mode:
                self._mode_until = self._ticks[d["tick_id"]] + CONTROL_MS
                self._halt("SET_MODE", mode=mode, cancel=True)
                self._accept(d)
                return
        elif op == "START_AUTO":
            return self._start(d)
        self._ack(d["command_id"], "APPLIED")

    def _start(self, d):
        if self._state != S.AUTO_READY:
            return "WRONG_STATE"
        if d["mission_id"] in self._missions:
            return "ID_CONFLICT"
        if not 0 < d["max_pwm"] <= self._limit:
            return "OUT_OF_RANGE"
        if d["task"] == "FOLLOW_LINE" and d["loss_policy"] == "STOP":
            self._mission_until = None
        elif d["task"] == d["loss_policy"] == "TO_CHECKPOINT" and self._segment:
            s = self._segment
            if (s.environment_id != self._environment or s.map_version != self._map
                    or any(d[k] != getattr(s, k) for k in (
                        "run_id", "mission_id", "map_version", "segment_id",
                        "checkpoint_id", "profile_id"))):
                return "UNSUPPORTED_CAPABILITY"
            if (d["max_pwm"] > s.max_pwm
                    or not s.braking_ms < d["max_silence_ms"] <= s.max_silence_ms
                    or not s.braking_ms < d["mission_timeout_ms"] <= s.mission_timeout_ms):
                return "OUT_OF_RANGE"
            self._mission_until = self._now + d["mission_timeout_ms"]
        else:
            return "UNSUPPORTED_CAPABILITY"
        self._mission = d.copy()
        self._missions.add(d["mission_id"])
        self._since = self._now
        self._streak = 0
        self._change(S.AUTO_ACQUIRE, "START_AUTO")
        self._record("ACQUIRING", "START_AUTO")
        self._accept(d)

    def _observation_error(self, e):
        if (self._state not in AUTO or e.boot_id != self._boot or e.run_id != self._run
                or e.mission_id != self._mission["mission_id"]
                or not uint(e.drive_epoch) or e.drive_epoch != self._epoch):
            return "STALE_CONTEXT"
        if (not uint(e.frame_id) or e.frame_id <= self._frame or not uint(e.capture_ms)
                or e.capture_ms <= max(self._since, self._capture)
                or not 0 <= self._now - e.capture_ms < CAMERA_MS):
            return "STALE_FRAME"

    def _hazard(self, e):
        checkpoint = self._mission_until is not None
        if e.sensor_ok is not True:
            return "SENSOR_ERROR", S.FAULT
        if (e.collision_state not in ("NOT_AVAILABLE", "CLEAR")
                or checkpoint and e.collision_state != "CLEAR"):
            return "COLLISION_UNSAFE", S.BLOCKED
        if checkpoint and e.segment_confirmed is not True:
            return "SEGMENT_UNCERTAIN", S.BLOCKED
        if e.path_ok is not True and self._state != S.AUTO_ACQUIRE:
            return "TRACK_LOST", S.BLOCKED

    def _observe(self, e):
        error = self._observation_error(e)
        if error:
            self._drops.append(error)
            return
        hazard = self._hazard(e)
        if hazard:
            self._halt(*hazard)
            return
        self._frame, self._capture = e.frame_id, e.capture_ms
        checkpoint = self._mission_until is not None
        self._collision = e.collision_state if self._segment else "NOT_AVAILABLE"
        if e.path_ok is not True:
            self._streak = 0
            return
        if e.arrived_checkpoint_id is not None:
            if (not checkpoint or self._state == S.AUTO_ACQUIRE
                    or e.arrived_checkpoint_id != self._segment.checkpoint_id):
                self._halt("UNEXPECTED_CHECKPOINT", S.BLOCKED)
            else:
                reason = "DESTINATION_REACHED" if self._segment.is_destination else "CHECKPOINT_REACHED"
                self._halt(reason, arrival=True)
            return
        if self._state == S.AUTO_ACQUIRE:
            self._streak += 1
            if self._streak < 3:
                return
            self._change(S.AUTO_ACTIVE, "TRACK_ACQUIRED")
            self._record("RUNNING", "TRACK_ACQUIRED")
            self._finish_pending(True)
        deadline = self._local_until if self._state == S.AUTO_LOCAL else self._session_until
        if checkpoint:
            deadline = min(deadline, self._mission_until - self._segment.braking_ms)
        self._grant(self._mission["max_pwm"], min(deadline, e.capture_ms + CAMERA_MS),
                    frame_id=e.frame_id)

    def _view(self, frame):
        if (frame.boot_id == self._boot and uint(frame.frame_id) and uint(frame.capture_ms)
                and frame.frame_id > self._latest_view_id
                and frame.capture_ms > self._latest_camera_ms
                and 0 <= self._now - frame.capture_ms < VIEW_MS):
            self._latest_view_id = frame.frame_id
            self._latest_camera_ms = frame.capture_ms
            self._views[frame.frame_id] = frame.capture_ms

    def _manual(self, d, issued):
        if (self._state.mode != "MANUAL" or d["run_id"] != self._run
                or d["drive_epoch"] != self._epoch or self._echo is None):
            return "STALE_CONTEXT"
        if d["seq"] <= self._manual_seq or d["tick_id"] < self._manual_tick:
            return "STALE_SAMPLE"
        if self._state == S.MANUAL_READY and d["tick_id"] == self._manual_tick:
            return "STALE_SAMPLE"
        self._manual_seq, self._manual_tick = d["seq"], d["tick_id"]
        if self._state == S.MANUAL_ACTIVE and not d["deadman"]:
            self._halt("BUTTON_RELEASED", mode="MANUAL")
            return
        # The mock pad has to receive a neutral acknowledgement before it
        # can send a *new* press. Allow this round trip only at confirmed zero.
        # Neither the accepted packet age nor any moving grant is extended.
        neutral_only = (self._mock_pad and self._require_view and self._zero
                        and self._state == S.MANUAL_READY and not d["deadman"])
        deadline = min(issued + (ECHO_MS if neutral_only else MANUAL_MS), self._session_until)
        if self._require_view:
            capture = self._views.get(d["view_frame_id"])
            camera_until = self._latest_camera_ms + CAMERA_MS
            if capture is None or capture < self._since or self._now >= camera_until:
                self._armed = False
                if self._state == S.MANUAL_ACTIVE:
                    self._halt("VIEW_EXPIRED", mode="MANUAL")
                return "STALE_VIEW"
            deadline = min(deadline, capture + VIEW_MS, camera_until)
        if not d["deadman"]:
            self._armed = d["throttle"] == d["steering"] == 0
            self._neutral_until = deadline
            return None if self._armed else "NOT_NEUTRAL"
        if not self._armed:
            return "NOT_ARMED"
        motion = d.get("mock_motion")
        if motion and not self._mock_pad:
            return "PAD_DISABLED"
        if self._state == S.MANUAL_ACTIVE and self._permit and motion != self._permit.mock_motion:
            self._halt("DIRECTION_CHANGE", mode="MANUAL")
            return "NOT_ARMED"
        if self._state == S.MANUAL_READY:
            self._change(S.MANUAL_ACTIVE, "NEW_PRESS")
        limit = self._limit if d["throttle"] > 0 else 0.0
        self._grant(limit, deadline, seq=d["seq"], throttle=d["throttle"],
                    steering=d["steering"], frame_id=d["view_frame_id"], mock_motion=motion)

    def _grant(self, limit, deadline, **source):
        if self._state not in MOVING or self._inhibits or self._now >= deadline:
            self._halt("INVALID_GRANT", S.FAULT)
            return
        self._zero = False
        self._permit = Permit(self._boot, self._run, (self._mission or {}).get("mission_id"),
                              self._epoch, self._state, limit, self._now,
                              min(deadline, self._now + OUTPUT_MS), **source)
