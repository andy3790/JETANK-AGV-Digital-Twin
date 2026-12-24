"""Local 2A driver. Only the control loop consumes events and writes the motor."""

from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass, replace
from threading import get_ident
from time import monotonic_ns
from typing import Callable, Protocol
from weakref import WeakValueDictionary

from agv_system.control import (
    BootReport, ChecksPassed, Connected, Controller, Disconnected, Fault, LockResult,
    Message, Observation, Obstacle, Result, State, Status, ViewFrame,
)
from .frames import Frame, FrameFeed, Subscription
from .motor import Command, MotorDouble, Output, ZERO, local_stop, manual_pwm


def monotonic_ms():
    return monotonic_ns() // 1_000_000


@dataclass(frozen=True)
class Steering:
    path_ok: bool
    pwm: tuple[float, float] | None
    cause: str
    rejoin: str | None = None


class Policy(Protocol):
    def __call__(self, frame: Frame, speed: float, clock: Callable[[], int]) -> Steering: ...


@dataclass(frozen=True)
class Cycle:
    ms: int
    result: Result
    outputs: tuple[Output, ...]
    view: ViewFrame | None = None
    observation: Observation | None = None
    steering: Steering | None = None
    discarded_frame: int | None = None
    inference_frame: ViewFrame | None = None


def _context(s: Status):
    return s.boot_id, s.run_id, s.mission_id, s.drive_epoch


def _uint(n):
    return type(n) is int and n >= 0


def _malformed_input(result, previous, seen_rejections):
    # Compare against the revision on entry, not the final one. A valid
    # sample in this batch can advance the revision after a fresh error.
    prior_rev = previous.state_rev if previous else 0
    reasons = ("BAD_PAYLOAD", "OUT_OF_RANGE")
    malformed = any(reason in reasons for reason in result.drops)
    rejected = [a for a in result.acks if a.result == "REJECTED" and a.reason in reasons]
    # At the same revision, 2A replays the original frozen Ack. A fresh
    # schema rejection can have identical fields without reserving the ID.
    fresh = any(a.state_rev >= prior_rev and seen_rejections.get(id(a)) is not a
                for a in rejected)
    if result.status.state_rev != prior_rev:
        seen_rejections.clear()
    for ack in rejected:
        if ack.state_rev == result.status.state_rev:
            seen_rejections[id(ack)] = ack
    return malformed or fresh


def _accepted_speed(events, result):
    """Bind the new mission to its own ACCEPTED response in the 2A batch."""
    s = result.status
    cid = s.last_command_id
    # 2A emits one ordered response per non-retained control message with
    # this ID, including schema rejections that do not reserve the ID.
    bodies = [e.payload for e in events
              if isinstance(e, Message) and e.topic == "cmd/control" and e.retained is False
              and type(e.payload) is dict and e.payload.get("command_id") == cid]
    replies = [a for a in result.acks if a.command_id == cid]
    if not cid or len(bodies) != len(replies):
        return None
    accepted = None
    for body, ack in zip(bodies, replies):
        if ack.result != "ACCEPTED":
            continue
        if (ack.state != State.AUTO_ACQUIRE or ack.state_rev != s.state_rev
                or ack.drive_epoch != s.drive_epoch or body.get("op") != "START_AUTO"
                or body.get("run_id") != s.run_id or body.get("mission_id") != s.mission_id
                or (accepted is not None and body != accepted)):
            return None
        accepted = body
    speed = accepted.get("max_pwm") if accepted else None
    return speed if type(speed) in (float, int) and 0 < speed <= 1 else None


class DriveService:
    """Construct, step and close on one thread. Input and recording are nonblocking."""

    def __init__(self, boot_id: str, *, frames: FrameFeed, motor: MotorDouble,
                 clock: Callable[[], int], records, policy_factory: Callable[[], Policy],
                 mock_max_pwm: float | None = None, mock_pad: bool = False,
                 fresh_start: bool = False):
        if type(motor) is not MotorDouble:
            raise TypeError("this service is restricted to MotorDouble")
        self._fsm = Controller(boot_id, mock_max_pwm=mock_max_pwm, require_view=True,
                               mock_pad=mock_pad)
        self._owner = get_ident()
        self._clock, self._records = clock, records
        self._frames, self._motor = frames, motor
        self._factory = policy_factory
        self._fresh_start = fresh_start
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="lane")
        self._policy = self._future = self._job = None
        self._latest = self._result = None
        self._seen_rejections = WeakValueDictionary()
        self._speed = self._since = self._submitted = None
        self._manual_ms = None
        self._outer = 0.
        self._closed = False
        self.unsaved = None
        self._frames._claim()
        self._startup_zero = motor._claim(boot_id, clock, mock_max_pwm or 0.)

    def subscribe(self) -> Subscription:
        return Subscription(lambda: self._latest)

    @property
    def result(self) -> Result:
        return self._result

    def start(self, *, locked: bool | None, checks_ok: bool, interrupted_run_id=None):
        """Supply trusted lock-read and self-test results once at boot."""
        if self._result is not None:
            raise RuntimeError("already started")
        report = BootReport(locked, checks_ok, self._startup_zero, interrupted_run_id)
        return self._cycle((report,))

    def _view(self, frame, now):
        if frame is None or isinstance(frame, Fault):
            return frame
        old = self._latest
        if (frame.boot_id != self._result.status.boot_id or not _uint(frame.frame_id)
                or not _uint(frame.capture_ms) or not 0 <= now - frame.capture_ms < 200
                or (frame.pts_ns is not None and not _uint(frame.pts_ns))
                or (old and (frame.frame_id <= old.frame_id or frame.capture_ms <= old.capture_ms
                    or (old.pts_ns is not None and
                        (frame.pts_ns is None or frame.pts_ns <= old.pts_ns))))):
            return Fault("INVALID_CAMERA_FRAME")
        self._latest = frame
        return ViewFrame(frame.boot_id, frame.frame_id, frame.capture_ms)

    def _completed(self, now, events):
        """Detach an old worker without resetting its mutable history underneath it."""
        if self._future is None or not self._future.done():
            return None, None, None, None
        job, future = self._job, self._future
        self._job = self._future = None
        context, frame = job
        if (context != _context(self._result.status)
                or self._result.status.state not in (State.BLOCKED, State.AUTO_ACQUIRE, State.AUTO_ACTIVE)):
            return None, None, frame.frame_id, None
        if now - frame.capture_ms >= 200:
            events.append(Fault("INFERENCE_EXPIRED"))
            return None, None, frame.frame_id, None
        try:
            steering = future.result()
        except Exception:
            events.append(Fault("INFERENCE_ERROR"))
            return None, None, frame.frame_id, None
        source = ViewFrame(frame.boot_id, frame.frame_id, frame.capture_ms)
        if self._result.status.state == State.BLOCKED:
            return None, steering, None, source  # Evidence only, never a 2A input.
        ok = steering.path_ok is True
        if (self._fresh_start and self._result.status.state == State.AUTO_ACQUIRE
                and now - frame.capture_ms > 100):
            # A cold Nano can spend most of the 200 ms observation budget
            # on one image. Reset the three-frame streak while still at zero.
            ok = False
        if self._result.status.state == State.AUTO_ACTIVE and steering.pwm is None:
            ok = False
        obs = Observation(*context, frame.frame_id, frame.capture_ms, ok)
        events.append(obs)
        return obs, steering, None, source

    def _schedule(self, now, previous, start_speed):
        s = self._result.status
        if (not previous or _context(previous) != _context(s)
                or (s.state == State.BLOCKED) != (previous.state == State.BLOCKED)):
            self._policy = self._submitted = None
            self._outer, self._manual_ms = 0., None
            self._since = now
            self._speed = start_speed if s.state == State.AUTO_ACQUIRE else None
        if s.state not in (State.AUTO_ACQUIRE, State.AUTO_ACTIVE, State.BLOCKED):
            return
        frame = self._latest
        if (self._future is not None or frame is None or frame.frame_id == self._submitted
                or frame.capture_ms <= self._since or now - frame.capture_ms >= 200):
            return
        if (self._fresh_start and s.state == State.AUTO_ACQUIRE
                and now - frame.capture_ms > 25):
            # Wait for the next camera sample during acquisition only.
            # The acquisition timeout and the active watchdog stay unchanged.
            return
        self._submitted = frame.frame_id
        self._job = (_context(s), frame)
        # A new mission never shares a MatDrive, even if the previous call is still running.
        if self._policy is None:
            self._policy = self._factory()
        speed = .4 if s.state == State.BLOCKED else self._speed
        self._future = self._pool.submit(self._policy, frame, speed, self._clock)

    def _command(self, obs, steering):
        p = self._result.permit
        if not p:
            return None
        if p.state == State.MANUAL_ACTIVE:
            elapsed = 50 if self._manual_ms is None else p.issued_ms - self._manual_ms
            return Command(p, manual_pwm(p, self._outer, elapsed))
        if (obs and obs.path_ok and steering.pwm is not None
                and (obs.boot_id, obs.run_id, obs.mission_id, obs.drive_epoch, obs.frame_id)
                == (p.boot_id, p.run_id, p.mission_id, p.drive_epoch, p.frame_id)):
            return Command(p, steering.pwm, obs.capture_ms)
        return None

    def step(self, *events) -> Cycle:
        if self._result is None:
            raise RuntimeError("start first")
        allowed = (Message, Connected, Disconnected, Fault, Obstacle, ChecksPassed, LockResult)
        if all(isinstance(e, allowed) for e in events):
            return self._cycle(events)

        # Keep the isolated input error at rest. During motion or in a mixed
        # batch an invalid object must never preempt a stop or leave PWM live.
        if len(events) == 1 and self._result.status.mode == "NONE":
            raise TypeError("internal event or unsupported input")
        safe = [e for e in events if isinstance(e, (Fault, Obstacle, Connected, Disconnected, LockResult))
                or (isinstance(e, Message) and e.topic == "cmd/stop")]
        if not any(isinstance(e, (Message, Fault)) for e in safe):
            safe.append(local_stop("INVALID_EDGE_INPUT"))
        return self._cycle(safe, invalid=True)

    def _advance(self, now, events, drops):
        result = self._fsm.step(now, *events)
        if drops:
            result = replace(result, drops=result.drops + drops)
        return result

    def _cycle(self, incoming, *, invalid=False):
        if self._closed or get_ident() != self._owner:
            raise RuntimeError("inactive or wrong control owner")
        try:
            # 2A and the policy must read the same snapshot of the control fields.
            events = [replace(e, payload=e.payload.copy())
                      if isinstance(e, Message) and e.topic == "cmd/control" and type(e.payload) is dict
                      else e for e in incoming]
            replies, drops = self._motor._poll()
            events.extend(replies)
            if invalid:
                drops += ("INVALID_EDGE_INPUT",)
            previous = self._result.status if self._result else None
            frame = self._frames._take() if previous else None
            now = self._clock()
            view = self._view(frame, now)
            if view:
                events.append(view)
            obs, steering, discarded, source = self._completed(now, events)
            if previous and previous.state in (State.AUTO_ACQUIRE, State.AUTO_ACTIVE):
                last = max(self._since, self._latest.capture_ms if self._latest else 0)
                if now - last >= 200:
                    events.append(Fault("CAMERA_STALL"))
                elif (self._job and self._job[0] == _context(previous)
                      and now - self._job[1].capture_ms >= 200):
                    events.append(Fault("INFERENCE_STALL"))
            self._result = self._advance(now, events, drops)
            # Observe rejections even in READY, before there is a permit.
            malformed = _malformed_input(self._result, previous, self._seen_rejections)
            start_speed = feedback = None
            if ((invalid and self._result.status.mode != "NONE")
                    or (self._result.permit and malformed)):
                # Also cover a rejected stop or a malformed wire message
                # accompanying a valid sample, before handing it to the motor.
                feedback = local_stop("INVALID_EDGE_INPUT")
            elif (self._result.status.state == State.AUTO_ACQUIRE
                    and (not previous or _context(previous) != _context(self._result.status))):
                start_speed = _accepted_speed(events, self._result)
                if start_speed is None:
                    feedback = Fault("AMBIGUOUS_START_AUTO")
            if feedback is None:
                feedback = self._motor._sync(self._result, self._command(obs, steering))
            if feedback:
                # This feedback became available only after the first step. Keep
                # its events, but expose only the final state and stop request.
                first = self._result
                halted = self._fsm.step(self._clock(), feedback)
                self._result = replace(halted, acks=first.acks + halted.acks,
                                       records=first.records + halted.records,
                                       drops=first.drops + halted.drops, tick=halted.tick or first.tick)
                self._motor._sync(self._result, None)
            outputs = self._motor._drain()
            for output in outputs:
                if output.permit and output.permit.state == State.MANUAL_ACTIVE:
                    self._outer, self._manual_ms = max(map(abs, output.pwm)), output.ms
                elif output.pwm == ZERO:
                    self._outer, self._manual_ms = 0., None
            cycle = Cycle(now, self._result, outputs, view if isinstance(view, ViewFrame)
                          else None, obs, steering, discarded, source)
            self._save(cycle)
            self._schedule(now, previous, start_speed)
            return cycle
        except BaseException:
            self.close()
            raise

    def _save(self, cycle):
        try:
            self._records.put_nowait(cycle)
        except Exception:
            self.unsaved = cycle
            raise

    def wait_inference(self, timeout=10.):
        """Replay barrier for a virtual clock. Never called by run()."""
        if self._future and wait([self._future], timeout).not_done:
            raise TimeoutError("replay inference")

    def run(self, receive, shutdown):
        """Poll one nonblocking event batch per turn, including when input is idle."""
        self._motor._start_timer(shutdown)
        try:
            while not shutdown.is_set():
                batch = tuple(receive())
                if shutdown.is_set():
                    # Keep concurrent faults, operator stops and lock writes.
                    self.step(*batch, local_stop("SERVICE_EXIT"))
                    break
                cycle = self.step(*batch)
                p = cycle.result.permit
                delay = min(5, max(0, p.expires_ms - self._clock())) if p else 5
                shutdown.wait(delay / 1000)
        finally:
            self.close()

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            if self._result and self.unsaved is None:
                replies, drops = self._motor._poll()
                events = list(replies)
                if self._result.status.mode != "NONE" or self._result.status.pending_mode:
                    events.append(local_stop("SERVICE_EXIT"))
                # As in _cycle, charge collection time against the deadline.
                now = self._clock()
                self._result = self._advance(now, events, drops)
                self._motor._sync(self._result, None)
                replies, drops = self._motor._poll()
                pending = self._result.stop
                if replies or drops or (pending and self._clock() >= pending.deadline_ms):
                    self._save(Cycle(now, self._result, self._motor._drain()))
                    now = self._clock()
                    self._result = self._advance(now, replies, drops)
                    self._motor._sync(self._result, None)
        finally:
            self._motor._close()
            self._pool.shutdown(wait=False, cancel_futures=True)
        if self._result and self.unsaved is None:
            self._save(Cycle(now, self._result, self._motor._drain()))

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
