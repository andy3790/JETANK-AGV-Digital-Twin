"""A synchronous, virtual-clock PWM sink. Never opens or forwards to a device."""

from agv_system.control import Result, State
from agv_system.edge import Output
from agv_system.edge.motor import manual_pwm


ZERO = (0., 0.)


class VirtualMotor:
    """One owner, no command queue. Stop replies must arrive in later step calls."""

    def __init__(self, boot_id, ceiling):
        self._boot, self._ceiling = boot_id, ceiling
        self.pwm = ZERO
        self.until_ms = None
        self._last = self._stop = None
        self._changed_ms = 0

    def _valid(self, now, result):
        p, s = result.permit, result.status
        if (s.boot_id != self._boot or s.inhibits or self._ceiling is None
                or not 0 <= p.max_pwm <= self._ceiling
                or not p.issued_ms <= now < p.expires_ms <= p.issued_ms + 180
                or (p.boot_id, p.state, p.drive_epoch, p.run_id, p.mission_id)
                != (s.boot_id, s.state, s.drive_epoch, s.run_id, s.mission_id)):
            return False
        remote = s.link_ok and s.authority == "REMOTE" and bool(s.session_id)
        if s.state == State.MANUAL_ACTIVE:
            return remote and s.manual_armed and p.seq == s.last_manual_seq
        if not p.mission_id or p.frame_id is None:
            return False
        if s.loss_policy == "TO_CHECKPOINT" and s.collision_state != "CLEAR":
            return False
        if s.state == State.AUTO_LOCAL:
            return (s.authority == "LOCAL" and not s.session_id and s.segment_id
                    and s.loss_policy == "TO_CHECKPOINT"
                    and p.expires_ms <= now + s.remaining_local_ms)
        return remote and s.state == State.AUTO_ACTIVE

    def apply(self, now: int, result: Result) -> Output | None:
        s, p = result.status, result.permit
        if result.stop:
            if self._stop == result.stop.stop_id:
                return None
            self._stop = result.stop.stop_id
            self.pwm, self.until_ms = ZERO, None
            self._changed_ms = now
            return Output(now, "stop", ZERO, s.drive_epoch, stop_id=self._stop)
        if not p:
            if self.until_ms is None:
                return None
            self.pwm, self.until_ms = ZERO, None
            self._changed_ms = now
            return Output(now, "revoked", ZERO, s.drive_epoch)

        # Only a new sample can write. A later echo, tick or reconnect cannot
        # rewrite even one still-valid PWM pair or extend its original lease.
        sample = (p.drive_epoch, p.seq, p.frame_id)
        if (not self._valid(now, result) or self.until_ms is not None and now >= self.until_ms
                or self._last != sample and p.issued_ms != now):
            # An invariant violation in the test controller must fail the trial
            # with the sink at zero. There is no other command consumer.
            self.pwm, self.until_ms = ZERO, None
            raise RuntimeError("invalid virtual motor permit")
        if self._last == sample:
            return None
        self._last = sample
        if p.state == State.MANUAL_ACTIVE:
            self.pwm = manual_pwm(p, max(self.pwm), now - self._changed_ms)
        else:
            # Straight virtual test leg only. This is not a steering controller.
            self.pwm = (p.max_pwm, p.max_pwm)
        self.until_ms = min(now + 180, p.expires_ms)
        self._changed_ms = now
        return Output(now, "apply", self.pwm, s.drive_epoch, p, self.until_ms)
