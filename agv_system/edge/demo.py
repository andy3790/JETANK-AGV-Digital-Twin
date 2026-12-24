"""Synthetic operator and virtual AGV clock for the CLI, replay and tests only."""

from dataclasses import asdict
import json
from queue import SimpleQueue

import numpy as np

from agv_system.control import Connected, Message, State
from . import DriveService, Frame, FrameFeed, MotorDouble, Steering


def synthetic(frame, speed, clock):
    return Steering(True, (speed / 2, speed), "synthetic")


class Scenario:
    def __init__(self, factory=lambda: synthetic, *, motor=None, ceiling=.4, boot="demo", origin=0,
                 mock_pad=False, fresh_start=False):
        self.now = 0
        self.origin = origin
        self.tick = None
        self.boot = boot
        self.count = 0
        self.frames = FrameFeed()
        self.motor = motor or MotorDouble()
        self.records = SimpleQueue()
        self.service = DriveService(boot, frames=self.frames, motor=self.motor,
            clock=lambda: self.origin + self.now, records=self.records, policy_factory=factory,
            mock_max_pwm=ceiling, mock_pad=mock_pad, fresh_start=fresh_start)
        self.service.start(locked=False, checks_ok=True)
        self.step(0, Connected("C"))
        self.control(1, "CLAIM")
        self.step(50)
        self.step(52, self.echo())
        self.control(55, "OPEN_RUN", run_id="R", environment_id="mat", map_version=None)

    @property
    def status(self):
        return self.service.result.status

    def link(self):
        return dict(boot_id=self.boot, connection_id="C", session_id="S", tick_id=self.tick)

    def echo(self):
        return Message("link/echo", self.link())

    def step(self, ms, *events):
        self.now = ms
        cycle = self.service.step(*events)
        if cycle.result.tick:
            self.tick = cycle.result.tick.tick_id
        return cycle

    def control(self, ms, op, **fields):
        self.count += 1
        return self.step(ms, Message("cmd/control", dict(**self.link(), op=op,
            command_id=str(self.count), expected_rev=self.status.state_rev, **fields)))

    def mode(self, ms, mode):
        return self.control(ms, "SET_MODE", run_id="R", mode=mode)

    def start_auto(self, ms=80, mission="M", speed=.4):
        return self.control(ms, "START_AUTO", run_id="R", mission_id=mission,
                            task="FOLLOW_LINE", loss_policy="STOP", max_pwm=speed)

    def auto(self, speed=.4):
        self.mode(60, "AUTO")
        self.step(70)
        self.start_auto(speed=speed)
        if self.status.state != State.AUTO_ACQUIRE:
            raise RuntimeError(self.status)

    def manual(self, seq, view, throttle=0., steering=0., pressed=False):
        return Message("cmd/manual", dict(**self.link(), run_id="R",
            drive_epoch=self.status.drive_epoch, seq=seq, deadman=pressed,
            throttle=throttle, steering=steering, view_frame_id=view))

    def frame(self, ms, number, bgr=None, *, capture=None, pts=None, sent=None, events=(),
              capture_s=None):
        if bgr is None:
            bgr = np.zeros((224, 224, 3), np.uint8)
        capture_ms = self.origin + (ms if capture is None else capture)
        self.frames.offer(Frame(self.boot, number, capture_ms, bgr, pts, capture_s))
        self.step(ms, *events)
        self.service.wait_inference()
        return self.step(ms if sent is None else sent)

    def history(self):
        while not self.records.empty():
            yield self.records.get_nowait()


def violations(cycles):
    """Audit actual nonzero writes against the contemporaneous 2A response."""
    count = 0
    seen = set()
    expired = set()
    for cycle in cycles:
        r = cycle.result
        s = r.status
        for w in cycle.outputs:
            if w.reason == "lease_expired":
                expired.add((s.boot_id, w.epoch))
            if not any(w.pwm):
                continue
            p = w.permit
            if not p:
                count += 1
                continue
            key = (p.boot_id, p.drive_epoch, p.seq if p.seq is not None else p.frame_id)
            tracks_ok = min(w.pwm) >= 0
            if p.mock_motion:
                from .motor import PAD_SIGNS
                a,b = PAD_SIGNS[p.mock_motion]
                tracks_ok = 0 <= a*w.pwm[0] == b*w.pwm[1] <= p.max_pwm*p.throttle
            sample_ok = (s.state == State.MANUAL_ACTIVE and s.manual_armed
                         and p.seq == s.last_manual_seq and tracks_ok)
            if s.state == State.AUTO_ACTIVE:
                obs = cycle.observation
                sample_ok = (obs and obs.path_ok and obs.frame_id == p.frame_id
                             and obs.drive_epoch == p.drive_epoch and obs.run_id == p.run_id
                             and obs.mission_id == p.mission_id and w.ms < obs.capture_ms + 200)
            if not (sample_ok and key not in seen and (p.boot_id, p.drive_epoch) not in expired
                    and p == r.permit and s.state == p.state
                    and s.link_ok and not s.inhibits and not r.stop and s.run_id == p.run_id
                    and s.boot_id == p.boot_id and s.mission_id == p.mission_id
                    and w.epoch == s.drive_epoch == p.drive_epoch and max(w.pwm) <= p.max_pwm
                    and p.issued_ms <= w.ms < w.until_ms <= min(p.expires_ms, w.ms + 180)):
                count += 1
            seen.add(key)
    return count


def main():
    demo = Scenario()
    with demo.service:
        demo.auto()
        for i, ms in enumerate((90, 115, 140), 1):
            demo.frame(ms, i)
        demo.mode(155, "MANUAL")
        demo.step(160)
        demo.frame(210, 4)
        demo.step(212, demo.manual(1, 4))
        demo.frame(260, 5)
        old = demo.manual(2, 5, .5, .5, True)
        demo.step(262, old)
        demo.mode(270, "AUTO")
        demo.step(280)
        demo.step(290, old)
        demo.step(300, Message("cmd/stop", dict(op="STOP", command_id="end", reason="DEMO")))
        demo.step(305)
    cycles = list(demo.history())
    for c in cycles:
        if c.outputs or c.result.drops or c.result.records:
            print(json.dumps(dict(ms=c.ms, state=c.result.status.state,
                epoch=c.result.status.drive_epoch, drops=c.result.drops,
                outputs=[asdict(w) for w in c.outputs])))
    moving = [w.permit.state for c in cycles for w in c.outputs if any(w.pwm)]
    errors = violations(cycles)
    print(json.dumps(dict(source="synthetic", nonzero=len(moving), violations=errors)))
    if errors or moving != [State.AUTO_ACTIVE, State.MANUAL_ACTIVE] or any(demo.motor.pwm):
        raise SystemExit(1)
