"""Single-owner, memory-only motor boundary. All deadlines are absolute AGV ms."""

from collections import deque
from dataclasses import dataclass
from math import isfinite
from threading import Condition, Thread
from uuid import uuid4

from agv_system.control import Fault, Message, Permit, Result, State, StopReply


ZERO = (0., 0.)


def local_stop(reason: str) -> Message:
    return Message("cmd/stop", dict(op="STOP", command_id=uuid4().hex, reason=reason))


@dataclass(frozen=True)
class Command:
    permit: Permit
    pwm: tuple[float, float]
    capture_ms: int | None = None


@dataclass(frozen=True)
class Output:
    ms: int
    reason: str
    pwm: tuple[float, float]
    epoch: int
    permit: Permit | None = None
    until_ms: int | None = None
    stop_id: str | None = None


PAD_SIGNS = {"forward": (1, 1), "back": (-1, -1), "left": (-1, 1), "right": (1, -1)}


def manual_pwm(p: Permit, previous: float, elapsed_ms: int) -> tuple[float, float]:
    """Limit positive acceleration of the outside track. Braking is immediate."""
    outer = min(p.max_pwm * p.throttle, previous + 2.6 * max(0, elapsed_ms) / 1000)
    if p.mock_motion:
        a, b = PAD_SIGNS[p.mock_motion]
        return a * outer, b * outer
    inner = outer * (1 - abs(p.steering))
    return (inner, outer) if p.steering >= 0 else (outer, inner)


def _allowed(cmd: Command, result: Result, now: int, ceiling: float) -> bool:
    p, s = cmd.permit, result.status
    if (type(cmd.pwm) is not tuple or len(cmd.pwm) != 2
            or any(type(v) not in (int, float) or not isfinite(v) for v in cmd.pwm)
            or p != result.permit or result.stop or s.inhibits or not s.link_ok
            or s.authority != "REMOTE" or not p.issued_ms <= now < p.expires_ms
            or (p.boot_id, p.drive_epoch, p.state, p.run_id, p.mission_id)
            != (s.boot_id, s.drive_epoch, s.state, s.run_id, s.mission_id)
            or not 0 <= p.max_pwm <= ceiling <= 1):
        return False
    if p.state == State.MANUAL_ACTIVE:
        if not s.manual_armed or p.seq != s.last_manual_seq or p.seq is None:
            return False
        if p.mock_motion:
            if p.mock_motion not in PAD_SIGNS or p.steering != 0 or not 0 < p.throttle <= 1:
                return False
            a, b = PAD_SIGNS[p.mock_motion]
            return 0 <= a * cmd.pwm[0] == b * cmd.pwm[1] <= p.max_pwm * p.throttle
        floor = 0.
    elif p.state == State.AUTO_ACTIVE:
        if (not p.mission_id or p.frame_id is None or cmd.capture_ms is None
                or not 0 <= now - cmd.capture_ms < 200):
            return False
        # The signed inner-track envelope used by the extracted motor_worker.
        floor = -round(min(.18, .45 * max(0., round(max(cmd.pwm), 6))), 6)
    else:
        return False
    return all(floor <= v <= p.max_pwm for v in cmd.pwm)


class MotorDouble:
    """One simulated endpoint per boot. No robot factory or device fallback.

    The clock can be stepped manually. run() also enables an independent timer.
    Stop acknowledgements are always delivered in a subsequent input batch.
    """

    def __init__(self, *, auto_reply=True, startup_ok=True):
        self.auto_reply = auto_reply
        self.startup_ok = startup_ok
        self._cv = Condition()
        self._replies = deque()
        self._drops = []
        self._pending_stop = None
        self._shutdown = None
        self._log = deque()
        self._clock = self._timer = self._until = self._last_sample = None
        self._pwm = ZERO
        self._epoch = 0
        self._stop_id = None
        self._stop_epoch = 0
        self._expired_epoch = None
        self._closed = False

    def _claim(self, boot_id, clock, ceiling):
        with self._cv:
            if self._clock is not None:
                raise RuntimeError("motor already owned")
            self._boot, self._clock, self._ceiling = boot_id, clock, ceiling
            self._zero(clock(), "startup")
            return self.startup_ok is True

    def _zero(self, now, reason, stop_id=None):
        self._pwm, self._until = ZERO, None
        self._log.append(Output(now, reason, ZERO, self._epoch, stop_id=stop_id))
        self._cv.notify_all()

    def _expire(self, now):
        if self._until is not None and now >= self._until:
            # Shared by the timer, reads and the final write under the same lock.
            # Clearing PWM must not make this epoch eligible for a renewal.
            self._expired_epoch = self._epoch
            self._zero(now, "lease_expired")

    @property
    def pwm(self):
        with self._cv:
            self._expire(self._clock())
            return self._pwm

    def _watch(self):
        with self._cv:
            while not self._closed:
                now = self._clock()
                self._expire(now)
                delay = None if self._until is None else (self._until - now) / 1000
                self._cv.wait(delay)

    def _start_timer(self, shutdown=None):
        self._shutdown = shutdown
        self._timer = Thread(target=self._watch, name="mock-motor-watchdog", daemon=True)
        self._timer.start()

    def reply(self, reply: StopReply):
        """Accept the first terminal response to an already issued stop."""
        if not isinstance(reply, StopReply):
            raise TypeError("expected StopReply")
        with self._cv:
            if self._closed or self._pending_stop is None:
                self._drops.append("STALE_STOP")
                return
            self._reply_locked(reply, self._clock())

    def _reply_locked(self, reply, now):
        req = self._pending_stop
        if (reply.stop_id != req.stop_id or not self._issued_ms <= now < req.deadline_ms):
            self._drops.append("STALE_STOP")
            return
        if reply.result not in ("stop_returned", "failed") and not (
                reply.result == "already_stopped" and reply.verified is True):
            self._drops.append("UNVERIFIED_STOP")
            return
        self._pending_stop = None
        self._replies.append(reply)

    def _poll(self):
        with self._cv:
            self._expire(self._clock())
            replies, drops = tuple(self._replies), tuple(self._drops)
            self._replies.clear()
            self._drops.clear()
            return replies, drops

    def _drain(self):
        with self._cv:
            outputs = tuple(self._log)
            self._log.clear()
            return outputs

    def _sync(self, result: Result, command: Command | None) -> Fault | Message | None:
        with self._cv:
            if self._closed:
                raise RuntimeError("motor closed")
            now = self._clock()  # Sample again at the final write, even in the same step.
            self._expire(now)
            if result.status.boot_id != self._boot or result.status.drive_epoch < self._epoch:
                return
            if result.status.drive_epoch != self._epoch:
                self._epoch = result.status.drive_epoch
                self._last_sample = None
            if result.stop:
                req = result.stop
                if req.stop_id != self._stop_id:
                    self._stop_id = req.stop_id
                    self._stop_epoch = req.drive_epoch
                    self._zero(now, "stop", req.stop_id)
                    # Publish the request only after the zero write. The same
                    # lock serializes issuance, admission and duplicate removal.
                    self._issued_ms = max(now, req.requested_ms)
                    self._pending_stop = req
                    if self.auto_reply:
                        self._reply_locked(StopReply(req.stop_id, "stop_returned"), now)
                return
            self._pending_stop = None
            if not result.permit:
                if self._pwm != ZERO:
                    self._zero(now, "revoked")
                # Only 2A can attest the corresponding stop reply and deadline.
                if (self._expired_epoch is not None
                        and self._expired_epoch < self._stop_epoch <= self._epoch
                        and result.status.motor_output == "ZERO_CONFIRMED"):
                    self._expired_epoch = None
                return
            p = result.permit
            sample = p.seq if p.seq is not None else p.frame_id
            if self._last_sample is not None and sample <= self._last_sample:
                return  # Even a valid echo cannot refresh the sample.
            if command is None or not _allowed(command, result, now, self._ceiling):
                self._zero(now, "rejected")
                self._replies.append(Fault("MOTOR_REJECTED"))
                return
            if self._expired_epoch is not None:
                # The new permit can be valid even though the old lease ended
                # between Controller.step and receipt. Revoke it before logging.
                return Fault("MOTOR_LEASE_EXPIRED")
            if self._shutdown is not None and self._shutdown.is_set():
                self._zero(now, "shutdown")
                return local_stop("SERVICE_EXIT")
            self._last_sample = sample
            self._pwm = command.pwm
            self._until = min(p.expires_ms, now + 180)
            if command.capture_ms is not None:
                self._until = min(self._until, command.capture_ms + 200)
            self._log.append(Output(now, "apply", self._pwm, self._epoch, p, self._until))
            self._cv.notify_all()

    def _close(self):
        with self._cv:
            self._closed = True
            self._pending_stop = None
            self._zero(self._clock(), "exit")
        if self._timer:
            self._timer.join()
