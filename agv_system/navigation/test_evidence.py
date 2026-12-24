"""Optional integration tests using 5A/5B synthetic images and MotorDouble."""

from dataclasses import replace
import unittest

from agv_system.edge import Frame
from agv_system.missions import JunctionSelector
from agv_system.missions.test_junction import THREE, LANE, fork
from agv_system.missions.test_runner import Run as MissionRig

from agv_system.navigation import (Fix, Passage, Rejected, RoadGraph, Run, Visit, candidate,
                                   record_arrival, record_branch)


class Capture(MissionRig):
    def locate(self, obs):
        self.observation = obs
        self.route_fix = super().locate(obs)
        return self.route_fix


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.g = RoadGraph("test", "v1", "double")
        self.run = Run("test", "v1", "R", "B")
        self.g.begin(self.run)
        self.start = Visit(visit_id="first", frame_id=1, capture_ms=50, kind="marker",
                           confidence=.9, node_id="entrance", match_ref="locate-1")
        self.via = Passage(segment_id="s1", from_visit="first", confidence=.9,
                           direction="forward", entry="south", exit="north",
                           traversal_ref="trace-1")

    def test_completed_stop_and_mismatches(self):
        r = Capture()
        self.addCleanup(r.runner.close)
        r.approach()
        outcome = r.step(r.now+1).event
        obs, fix = r.observation, r.route_fix
        self.assertEqual(outcome.physical_stop, "UNKNOWN")
        self.assertIsNone(candidate(self.run, obs, "c").stop_id)
        marker = candidate(self.run, obs, "m", component_id=obs.areas[0].component_id)
        self.assertEqual((marker.kind, marker.node_id), ("marker", None))
        self.g.observe(self.run, self.start)
        args = dict(graph=self.g, run=self.run, via=self.via, observation=obs,
                    route_fix=fix, outcome=outcome, visit_id="second", node_id="station")
        for change in [
                dict(observation=replace(obs, boot_id="stale")),
                dict(observation=replace(obs, stops=obs.stops*2)),
                dict(route_fix=replace(fix, frame_id=fix.frame_id-1)),
                dict(route_fix=replace(fix, matches=(replace(fix.matches[0], stop_id="other"),))),
                dict(via=replace(self.via, direction="reverse")),
                dict(outcome=replace(outcome, type="ABORTED")),
                dict(outcome=replace(outcome, zero_confirmed=False))]:
            with self.assertRaises(Rejected):
                record_arrival(**(args | change))
        record_arrival(**args)
        self.assertTrue(self.g.snapshot()["segments"][0]["verified"])
        self.g.end(self.run)
        job = replace(self.run, run_id="R2")
        self.g.begin(job)
        start = Fix(run=job, node_id="entrance", direction="forward", approach="south",
                    frame_id=100, capture_ms=3000, confirmed=True)
        result = self.g.preview(job, start, "A-east", agv_now_ms=3100)
        self.assertEqual(result["area_id"], "A")
        self.assertFalse(result["approved"])
        self.assertEqual([s["segment_id"] for s in result["segments"]], ["s1"])

    def test_branch_requires_selected_and_reacquired(self):
        self.g.observe(self.run, replace(self.start, kind="junction"))
        selector = JunctionSelector("LEFT")
        samples = []
        for i, image in enumerate([THREE]*3 + [fork(x) for x in (74, 96, 112)], 1):
            frame = Frame("B", i, i*50, image)
            samples.append((frame, selector.step(frame, i*50+1, LANE)))
        target = Visit(visit_id="exit", frame_id=7, capture_ms=350, kind="marker",
                       confidence=.9, node_id="north", match_ref="locate-2")
        via = replace(self.via, turn="LEFT")
        for p, rows, end in [(via, samples[:-1], target), (replace(via, turn="RIGHT"), samples, target),
                             (via, samples, replace(target, frame_id=4)),
                             (via, samples[::-1], target)]:
            with self.assertRaises(Rejected):
                record_branch(self.g, self.run, p, rows, end)
        record_branch(self.g, self.run, via, samples, target)
        edge, = self.g.snapshot()["segments"]
        self.assertTrue(edge["verified"])
        self.assertEqual(edge["evidence"][0]["branch_ref"], "B/1-6/LEFT")
