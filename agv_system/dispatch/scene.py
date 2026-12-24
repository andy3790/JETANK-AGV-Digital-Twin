"""Fixed synthetic survey and independent position/association doubles."""

import cv2
import numpy as np

from agv_system.edge import Frame, Steering
from agv_system.missions import JunctionSelector, RouteFix, StopMatch
from agv_system.navigation import Fix, Passage, RoadGraph, Run, Visit
from agv_system.safety import Collision, Passage as Detection, SegmentBlocked, assess
from agv_system.safety.trials import road

from .route import MockCapabilities, require


# The simulator's fixture, never populated by a destination click.
EXITS = {"JB": ("J", "LEFT", "B"), "JK": ("J", "RIGHT", "K"), "KB": ("K", None, "B")}
PWM = .2
CRUISE_FRAMES = 40


def survey():
    graph = RoadGraph("demo", "v1", "synthetic")
    run = Run("demo", "v1", "survey", "survey-boot")
    graph.begin(run)
    first = {}
    for i, (node, segment) in enumerate([("J", None), ("B", "JB"), ("J", None),
                                         ("K", "JK"), ("B", "KB"), ("X", None)], 1):
        tag = f"v{i}"
        stop = node != "J"
        visit = Visit(visit_id=tag, frame_id=i, capture_ms=i * 50, node_id=node,
                      match_ref=f"fix-{i}", revisit_of=first.get(node), confidence=.9,
                      kind="stop" if stop else "junction",
                      area_id="area-" + node if stop else None,
                      stop_id="stop-" + node if stop else None)
        first.setdefault(node, tag)
        via = None
        if segment:
            turn = EXITS[segment][1]
            via = Passage(segment_id=segment, from_visit=f"v{i-1}", direction="forward",
                          confidence=.9, entry="main", exit="main", turn=turn,
                          branch_ref=f"branch-{i}" if turn else None,
                          traversal_ref=f"survey/{segment}", arrival_ref=f"arrival-{i}")
        graph.observe(run, visit, via)
    graph.end(run)
    return graph


def lane(_frame, speed, _clock):
    return Steering(True, (speed, speed), "mock-lane")


def branch_check(turn):
    """Offline capability check only. Never forward selector preview PWM."""
    selector = JunctionSelector(turn)
    xs = (74, 96, 112) if turn == "LEFT" else (150, 128, 112)
    for i, arms in enumerate([(52, 112, 172)] * 3 + [(x,) for x in xs], 1):
        bgr = np.full((224, 224, 3), 195, np.uint8)
        cv2.line(bgr, (112, 223), (112, 150), (35,) * 3, 11)
        for x in arms:
            cv2.line(bgr, (112, 150), (x, 40), (35,) * 3, 11)
        frame = Frame("fork-sample", i, i * 50, bgr)
        result = selector.step(frame, i * 50, lane(frame, PWM, None))
        if i == 3 and (result.phase != "SELECTED" or result.selected.direction != turn):
            return False
    return result.phase == "REACQUIRED"


class Scene:
    def __init__(self):
        turns = frozenset(t for t in ("LEFT", "RIGHT") if branch_check(t))
        self.profile = MockCapabilities(turns, True, PWM)
        self.node = None
        self.leg = None
        self.index = 0
        self.number = 0
        self.last = None
        self.blank = np.full((224, 224, 3), 185, np.uint8)
        self.blank[:, 107:117] = 55

    def new_run(self):
        # A new synthetic trial is staged at J. Wait for its first capture.
        self.node, self.last = "J", None

    def start(self, plan, edge):
        require(EXITS.get(plan.leg.segment_id) == (self.node, edge["turn"], edge["end"])
                and edge["start"] == self.node and edge["entry"] == edge["exit"] == "main"
                and plan.leg.direction == "forward", "WRONG_START_OR_EXIT")
        self.leg, self.index = plan.leg, 0

    def capture(self, boot, now, moving):
        self.number += 1
        image = self.blank
        if moving:
            i = self.index - CRUISE_FRAMES
            if i >= 0:
                image = road(min(i, 6))
            self.index += 1
        self.last = Frame(boot, self.number, now, image)
        return self.last

    def position(self, run):
        if self.last and self.node:
            return Fix(run=run, node_id=self.node, direction="forward", approach="main",
                       frame_id=self.number, capture_ms=self.last.capture_ms, confirmed=True)

    def locate(self, observation):
        leg = self.leg
        if not leg:
            return None
        node = EXITS[leg.segment_id][2]
        matches = tuple(StopMatch("area-" + node, "stop-" + node, p.support_components)
                        for p in observation.stops)
        return RouteFix(leg, observation.frame_id, observation.capture_ms, True, matches)

    def stopped(self, event, blocked):
        # The scripted obstruction is at the entrance. Other interrupted
        # motion has no known node. Do not snap it back to the previous stop.
        if event.zero_confirmed and event.type == "COMPLETED" and self.index >= CRUISE_FRAMES + 7:
            self.node = EXITS[self.leg.segment_id][2]
        elif not (blocked and event.zero_confirmed and self.index < CRUISE_FRAMES):
            self.node = None
        self.leg = None
        self.last = None

    def obstacle(self, plan, now, revision):
        """Inject a 6B observation at the entrance, without a second motor owner."""
        leg, frame = plan.leg, self.last
        candidate = "v160_w+000"
        detection = Detection(leg, frame.frame_id, frame.capture_ms, .08, 0., ("blocked",) * 16)
        if assess(detection, leg, frame.frame_id, frame.capture_ms, now, candidate) != Collision.BLOCKED:
            return None
        return SegmentBlocked(f"{leg.boot_id}:blocked:{leg.drive_epoch}:{frame.frame_id}",
                              leg.boot_id, leg.run_id, leg.environment_id, leg.map_version,
                              leg.mission_id, revision, leg.drive_epoch, "SEGMENT_BLOCKED",
                              "OBSTACLE", now, leg.segment_id, leg.direction, plan.stop_id,
                              frame.frame_id, frame.capture_ms, candidate)
