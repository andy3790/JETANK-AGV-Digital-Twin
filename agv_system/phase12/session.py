"""One local permit, one Qt owner, one start. Compatible with Jetson Python 3.6."""
from collections import deque
from math import hypot
from uuid import uuid4

from .course import checked, Trip
from .positions import at_start
from .turn import PWM, checked_turn
from .fastest import PADS
from agv_system.phase11.lap_window import valid_cruise

PREFIX = "jetank/field/v2/"
FINAL = ("arrived", "stopped", "failed")
ACTIVE = ("reserved", "driving", "stopping", "verifying")
MAX_ECHO = 1.25


class Mission:
    def __init__(self, tag, now, live, cruise=.75, ceiling=1., fixed=False, pivot_only=False):
        if pivot_only:
            if not live or fixed or ceiling<PWM:
                raise ValueError("invalid pivot permit")
            cruise = ceiling = PWM
            fixed = True
        self.pivot_only = pivot_only
        if not valid_cruise(cruise) or not valid_cruise(ceiling) or cruise > ceiling:
            raise ValueError("invalid speed range")
        self.ceiling, self.fixed = ceiling, fixed
        self.pose = self.pose_stamp = None
        self.explicit_speed = False
        self.cruise = cruise
        self.local_stage, self.pwm, self.braking = 0, 0., False
        self.tag, self.live = tag, live
        self.session = uuid4().hex
        self.phase, self.reason = ("ready" if live else "waiting"), ""
        self.number, self.responses = 0, deque(maxlen=20)
        self.deadline = now + 100.
        self.owner = self.token = self.spec = self.trip = None
        self.observed = self.echo = self.started = self.point = None
        self.ready_samples = deque(maxlen=3)
        self.zero = None
        self.prev = 0
        self.stop_time = None
        self.leg = "turn" if pivot_only else "road"
        self.camera_session = self.session
        self.active = None
        self.interactive = False
        self.target = self.target_time = self.change = self.via = None

    def report(self, now):
        self.number += 1
        self.responses.append((self.number, now))
        fresh = self.pose_stamp is not None and 0 <= now-self.pose_stamp < .65
        return dict(session=self.session, run=self.tag, live=self.live, seq=self.number,
                    cruise=self.cruise, ceiling=self.ceiling, fixed=self.fixed,
                    pose=self.pose if fresh and self.live and self.phase == "driving" else None,
                    phase=self.phase, reason=self.reason, owner=self.owner, token=self.token,
                    spec=self.spec, zero=self.zero, point=self.point, stage=self.trip.stage if self.trip else self.local_stage,
                    pwm=self.pwm, braking=self.braking, onboard=self.live, pivot_only=self.pivot_only,
                    leg=self.leg,camera_session=self.camera_session,interactive=self.interactive,
                    target=self.target,change=self.change,via=self.via,
                    heading=(self.active or {}).get("direction","ccw"),
                    destination=self.target if self.change in ("direct","lap","pivot")
                    else (self.active or {}).get("goal"))

    def stop(self, why, now):
        if self.phase in FINAL:
            return
        if self.phase in ("waiting", "ready", "reserved"):
            self.phase, self.reason = "stopped", why
        elif self.phase == "driving":
            self.phase, self.reason, self.stop_time = "stopping", why, now
        elif why == "cancel" and self.phase in ("stopping", "verifying"):
            self.reason = why
            if self.phase == "verifying":
                self.phase = "stopped"

    def command(self, packet, now):
        self.tick(now)
        if (not isinstance(packet, dict) or packet.get("session") != self.session
                or self.phase in FINAL):
            return
        op = packet.get("op")
        if op == "stop":
            self.stop("cancel", now)
            return
        seq, owner = packet.get("seq"), packet.get("owner")
        if (type(seq) is not int or not isinstance(owner, str) or len(owner) != 32
                or (self.owner and owner != self.owner)):
            return
        issued = next((stamp for n, stamp in self.responses if n == seq), None)
        if issued is None or not 0 <= now-issued < MAX_ECHO:
            return
        if op == "reserve" and self.phase == "ready":
            requested = packet.get("cruise", self.cruise)
            if (not valid_cruise(requested) or requested > self.ceiling
                    or (self.fixed and requested != self.cruise)):
                return
            spec = (checked_turn if self.pivot_only else checked)(packet.get("spec"))
            if spec["mode"]=="fastest" and (not self.live or self.fixed
                    or spec["cruise"]!=requested or spec["ceiling"]!=self.ceiling):
                return
            interactive = packet.get("interactive",False)
            if type(interactive) is not bool or (interactive and (
                    not self.live or self.fixed or spec["mode"] not in ("auto","fastest")
                    or spec.get("blocked") or spec.get("green")!="STRAIGHT"
                    or spec.get("red")!="STRAIGHT")):
                return
            if spec.get("direction") == "cw" and (self.fixed or not self.live):
                return  # Legacy position recordings have a one-way gate order.
            self.spec = spec
            self.interactive = interactive
            self.active = spec
            if spec.get("pivot"):
                self.leg = "turn"
            self.explicit_speed = "cruise" in packet
            self.cruise = requested
            self.owner, self.token = owner, uuid4().hex
            self.phase, self.echo = "reserved", issued
        elif (op=="target" and self.phase=="driving" and self.interactive
              and self.owner==owner and self.token and packet.get("token")==self.token
              and self.leg=="road" and not self.braking and self.target is None
              and packet.get("goal") in PADS and packet.get("goal")!=self.active["goal"]):
            self.target,self.target_time,self.change = packet["goal"],issued,"pending"
        elif (self.owner == owner and self.token and packet.get("token") == self.token
              and op in ("start", "echo")):
            if op == "start" and self.phase == "reserved":
                if self.pivot_only:
                    checked_turn(packet.get("spec"))
                requested = packet.get("cruise", self.cruise)
                if (self.explicit_speed != ("cruise" in packet) or not valid_cruise(requested)
                        or self.cruise != requested):
                    self.stop("speed_changed", now)
                    return
                if (self.spec != packet.get("spec") or packet.get("interactive",False) is not self.interactive
                        or (not self.live and not self.at_origin(now))):
                    self.stop("origin", now)
                    return
                if not self.live:
                    self.trip = Trip(self.spec)
                    self.trip.observe(self.observed, self.point)
                self.phase, self.started = "driving", now
            self.echo = max(self.echo, issued)

    def at_origin(self, now):
        return (len(self.ready_samples) == 3 and self.observed is not None
                and 0 <= now-self.observed < .60 and self.point is not None
                and all(hypot(self.point[0]-p[0], self.point[1]-p[1]) <= 12
                        for p in self.ready_samples))

    def position(self, now, stamp, seq, point):
        if self.live:
            return  # The overhead track is solely for offline replay.
        self.tick(now)
        if self.phase in FINAL or seq <= self.prev:
            return
        if not 0 <= now-stamp < .60 or (self.observed is not None and stamp <= self.observed):
            self.stop("stale", now)
            return
        self.prev = seq
        if self.phase in ("waiting", "ready", "reserved"):
            if at_start(point):
                self.ready_samples.append(point)
            else:
                self.ready_samples.clear()
            self.point, self.observed = point, stamp
            if self.phase == "reserved":
                if not self.at_origin(now):
                    self.stop("origin", now)
            else:
                self.phase = "ready" if self.at_origin(now) else "waiting"
            return
        if self.phase == "verifying":
            if stamp > self.stop_time and self.trip.rest(stamp, point):
                self.phase = "arrived"
            self.point = point
            return
        if self.phase != "driving":
            return
        if point:
            if self.point and hypot(point[0]-self.point[0], point[1]-self.point[1]) > 95:
                self.stop("lost", now)
                return
            self.point, self.observed = point, stamp
        state = self.trip.observe(stamp, point)
        if state not in ("seen", "wait"):
            self.stop(state, now)

    def tick(self, now):
        if self.phase in FINAL:
            return
        if self.phase in ("waiting", "ready", "reserved") and now >= self.deadline:
            self.stop("expired", now)
        if self.phase == "ready" and not self.live and not self.at_origin(now):
            self.phase = "waiting"
            self.ready_samples.clear()
        if self.phase in ("reserved", "driving"):
            if now-self.echo >= MAX_ECHO:
                self.stop("link", now)
            elif not self.live and now-self.observed >= .60:
                self.stop("lost", now)
            elif self.started is not None and now-self.started >= 100.:
                self.stop("expired", now)
        elif self.phase == "verifying" and now-self.stop_time > 4.:
            self.phase, self.reason = "failed", "rest"

    def returned(self, now, confirmed, cause):
        """Call only after child exit. Missing proof must never imply arrival."""
        if self.phase == "driving":
            self.stop("worker", now)
        if self.phase != "stopping":
            return
        self.zero = confirmed
        if not confirmed:
            self.phase, self.reason = "failed", "zero"
        elif self.reason == "finish" and cause == "finish":
            self.phase, self.stop_time = "verifying", now
        elif self.reason == "finish":
            self.phase, self.reason = "failed", "worker"
        else:
            self.phase = "stopped"
