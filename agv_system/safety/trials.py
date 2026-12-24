"""Repeatable synthetic stimuli on the AGV clock, including actual 5A processing."""

from dataclasses import asdict

import cv2
import numpy as np

from agv_system.areas import AreaObserver
from agv_system.control import (
    BootReport, Connected, Disconnected, Message, Observation, StopReply, VerifiedMockSegment,
)
from agv_system.edge import Frame
from agv_system.missions import RouteFix, StopMatch, competing_lines

from .drive import LocalFrame, SafetyDrive
from .fixture import detection, verified
from .passage import Passage


SEGMENT = VerifiedMockSegment(
    run_id="A", mission_id="M", environment_id="E", map_version="v1",
    segment_id="X-Y", checkpoint_id="Y", profile_id="slow", max_pwm=.25,
    max_silence_ms=900, mission_timeout_ms=3000, braking_ms=70, is_destination=True,
)


def stop(op="STOP"):
    return Message("cmd/stop", dict(command_id="stop", op=op, reason="OPERATOR"))


def road(i):
    """Seven growing, approaching marker images. No labels enter image processing."""
    hsv = np.full((224, 224, 3), (0, 0, 185), np.uint8)
    hsv[50+12*i:86+14*i, 70-i:156+i] = (15, 180, 175)
    hsv[:, 107:117] = (0, 0, 55)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


class Trial:
    def __init__(self, *, profile=verified(SEGMENT), mode="AUTO", store=None):
        self.drive = SafetyDrive("B", mock_max_pwm=.35, profile=profile)
        self.trace = []
        self.store = store
        self.tick = self.cid = self.t = 0
        self.sid = "S"
        boot = (store.boot_report("B", checks_ok=True, zero_confirmed=True) if store
                else BootReport(False, True, True))
        self.step(0, boot, Connected("C"))
        self.step(1, self.cmd("CLAIM"))
        self.step(50)
        self.step(80, Message("link/echo", self.link()))  # issued at 50, received at 80
        self.step(90, self.cmd("OPEN_RUN", run_id="A", environment_id="E", map_version="v1"))
        self.step(100, self.cmd("SET_MODE", run_id="A", mode=mode))
        self.reply()

    def step(self, t, *events):
        self.t = t
        self.r = r = self.drive.step(t, *events)
        self.s = r.status
        if r.tick:
            self.tick = r.tick.tick_id
        if self.store:
            for event in r.records:
                self.store.record(event)
        d, out = self.drive.decision, self.drive.output
        self.trace.append(dict(
            ms=t, inputs=[type(e).__name__ for e in events], result=asdict(r),
            frames=[e.observations.frame_id for e in events if isinstance(e, LocalFrame)],
            decision=asdict(d) if d else None, pwm=self.drive.motor.pwm,
            write=asdict(out) if out else None))
        return r

    def link(self):
        return dict(boot_id=self.s.boot_id, connection_id=self.s.connection_id,
                    session_id=self.sid, tick_id=self.tick)

    def cmd(self, op, **fields):
        self.cid += 1
        return Message("cmd/control", dict(**self.link(), command_id=f"cmd{self.cid}",
                                           expected_rev=self.s.state_rev, op=op, **fields))

    def start(self, **fields):
        body = dict(run_id="A", mission_id="M", task="TO_CHECKPOINT", loss_policy="TO_CHECKPOINT",
                    segment_id="X-Y", checkpoint_id="Y", profile_id="slow", max_pwm=.20,
                    map_version="v1", max_silence_ms=900, mission_timeout_ms=3000)
        return self.cmd("START_AUTO", **{**body, **fields})

    def reply(self, dt=1):
        return self.step(self.t+dt, StopReply(self.r.stop.stop_id, "stop_returned"))

    def sample(self, *, dt=25, state="clear", y=None, target="Y", confirmed=True):
        leg = self.drive.leg
        at = self.t + dt
        obs, fix = detection(leg, at, at, y=y, stop=target, confirmed=confirmed)
        passage = Passage(leg, at, at, .08, 0., (state,)*16)
        return LocalFrame(obs, fix, passage, True, True)

    def active(self, **fields):
        self.request = self.start(**fields)
        self.step(110, self.request)
        for _ in range(3):
            self.step(self.t+25, self.sample())

    def lose(self, *events):
        return self.step(self.t+5, Disconnected("C"), *events)

    def local(self, **fields):
        self.active(**fields)
        self.lose()
        return self.step(self.t+25, self.sample())

    def approach(self):
        observer = AreaObserver()
        leg = self.drive.leg
        for i in range(7):
            at = self.t+25
            frame = Frame("B", at, at, road(i))
            obs = observer.observe(frame)
            # Test-only independent association for this scene and a lane double.
            matches = tuple(StopMatch("orange", "Y", p.support_components) for p in obs.stops)
            fix = RouteFix(leg, at, at, not competing_lines(frame), matches)
            passage = Passage(leg, at, at, .08, 0., ("clear",)*16)
            self.step(at, LocalFrame(obs, fix, passage, True, True))

    def reconnect(self):
        self.step(self.t, Connected("C2"))
        self.sid = "S2"
        self.step(self.t+1, self.cmd("CLAIM"), Message("link/echo", self.link()),
                  self.start(mission_id="M2"))

    def follow(self):
        self.step(110, self.cmd("START_AUTO", run_id="A", mission_id="M", task="FOLLOW_LINE",
                                max_pwm=.20, loss_policy="STOP"))
        for t in (135, 160, 185):
            self.step(t, Observation("B", "A", "M", self.s.drive_epoch, t, t, True))
