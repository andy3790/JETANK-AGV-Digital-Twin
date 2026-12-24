"""Regressions for the first 7A review, using only synthetic observations."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from agv_system.navigation import BlockEvent, Rejected, RoadGraph, TURNS
from agv_system.navigation.demo import JOB, example, position
from agv_system.navigation.test_graph import blank, leg, route, segments, visit


class FixOrderTests(unittest.TestCase):
    def setUp(self):
        self.g = example()
        self.a = position()
        self.j = replace(self.a, node_id="J", frame_id=901, capture_ms=45030)
        self.plan = self.g.preview(JOB, self.a, "stop-B", agv_now_ms=45010, supported_turns=TURNS)

    def recheck(self, fix):
        return self.g.recheck(JOB, fix, "stop-B", self.plan, agv_now_ms=45050, supported_turns=TURNS)

    def test_old_preview_after_new_position(self):
        self.assertEqual(route(self.g, self.j, now=45030), [("JB", "LEFT")])
        with self.assertRaisesRegex(Rejected, "PREVIEW_CHANGED"):
            self.recheck(self.j)
        for old in (self.a, replace(self.a, frame_id=899, capture_ms=44990)):
            with self.subTest(frame=old.frame_id), self.assertRaisesRegex(Rejected, "STALE_FIX"):
                self.recheck(old)

    def test_both_counters_must_advance(self):
        for frame, capture in ((899, 45010), (901, 44999), (901, 45000)):
            with self.subTest(frame=frame, capture=capture), self.assertRaisesRegex(Rejected, "STALE_FIX"):
                route(self.g, replace(self.a, frame_id=frame, capture_ms=capture))

    def test_same_frame_conflict_and_repeat(self):
        before = self.g.snapshot()
        for change in (dict(node_id="J"), dict(direction="reverse"), dict(approach="side"),
                       dict(capture_ms=45001)):
            with self.subTest(change=change), self.assertRaisesRegex(Rejected, "FIX_CONFLICT"):
                route(self.g, replace(self.a, **change))
        self.assertEqual(self.recheck(replace(self.a)), self.plan)
        self.assertEqual(route(self.g, self.a), [("AJ", None), ("JB", "LEFT")])
        self.assertEqual(self.g.snapshot(), before)

    def test_failed_recheck_still_advances_valid_fix(self):
        with self.assertRaisesRegex(Rejected, "PREVIEW_CHANGED"):
            self.recheck(self.j)
        with self.assertRaisesRegex(Rejected, "STALE_FIX"):
            self.recheck(self.a)

    def test_failed_search_still_advances_valid_fix(self):
        with self.assertRaisesRegex(Rejected, "UNREACHABLE"):
            route(self.g, self.j, turns=())
        with self.assertRaisesRegex(Rejected, "STALE_FIX"):
            self.recheck(self.a)

    def test_invalid_fix_cannot_advance_and_visit_still_applies(self):
        for bad in (replace(self.j, confirmed=False), replace(self.j, node_id="missing"),
                    replace(self.j, run=replace(JOB, boot_id="other"))):
            with self.assertRaises(Rejected):
                route(self.g, bad, now=45040)
        self.assertEqual(self.recheck(self.a), self.plan)
        self.g.observe(JOB, visit(901, "J", capture_ms=45030, kind="junction",
                                  revisit_of="v2", color=None))
        with self.assertRaisesRegex(Rejected, "STALE_FIX"):
            route(self.g, self.a)
        self.assertEqual(route(self.g, self.j), [("JB", "LEFT")])

    def test_new_run_and_reboot_do_not_inherit_fix(self):
        self.g.end(JOB)
        for run in (replace(JOB, run_id="second"), replace(JOB, run_id="third", boot_id="new")):
            self.g.begin(run)
            with self.assertRaisesRegex(Rejected, "FIX_MISMATCH"):
                route(self.g, self.a, run=run)
            start = replace(self.j, run=run, frame_id=1, capture_ms=10)
            self.assertEqual(route(self.g, start, run=run, now=20), [("JB", "LEFT")])
            self.g.end(run)


class TraversalTests(unittest.TestCase):
    def setUp(self):
        self.g = blank()
        self.g.observe(JOB, visit(1, "A", kind="junction"))
        self.g.observe(JOB, visit(2, "K"), leg(2, turn="RIGHT", branch_ref="right"))
        self.g.observe(JOB, visit(3, "B", kind="stop", area_id="b", stop_id="stop-B"),
                       leg(3, arrival_ref="arrive-3"))
        self.assertEqual(route(self.g), [("s2", "RIGHT"), ("s3", None)])

    def check_duplicate(self, graph):
        graph.observe(JOB, visit(4, "A", kind="junction", revisit_of="1"))
        end = visit(5, "B", kind="stop", area_id="b", stop_id="stop-B", revisit_of="3")
        shortcut = leg(5, turn="LEFT", branch_ref="left", arrival_ref="arrive-5",
                       traversal_ref="trace-2")
        before = graph.snapshot()
        with self.assertRaisesRegex(Rejected, "REUSED_EVIDENCE"):
            graph.observe(JOB, end, shortcut)
        self.assertEqual(graph.snapshot(), before)  # includes revision
        self.assertEqual(route(graph), [("s2", "RIGHT"), ("s3", None)])
        graph.observe(JOB, end, replace(shortcut, traversal_ref="run-log/s5@4-5"))
        self.assertEqual(route(graph), [("s5", "LEFT")])

    def test_duplicate_trace_cannot_create_shortcut(self):
        self.check_duplicate(self.g)

    def test_duplicate_trace_after_recovery(self):
        with TemporaryDirectory() as d:
            path = Path(d) / "graph.json"
            self.g.save(path)
            graph = RoadGraph.load(path)
            graph.reconcile(JOB)
            self.check_duplicate(graph)


def another_left(**updates):
    g = example()
    g.observe(JOB, visit(1, "J", kind="junction", color=None, revisit_of="v2"))
    p = leg(2, segment_id="JC", turn="LEFT", branch_ref="left-c", traversal_ref="trace-c",
            exit="other")
    g.observe(JOB, visit(2, "C", kind="stop", area_id="c", stop_id="stop-C"), replace(p, **updates))
    return g


class ExitTests(unittest.TestCase):
    def test_confirmed_exit_without_arrival_vetoes_left(self):
        g = another_left()
        with self.assertRaisesRegex(Rejected, "UNREACHABLE"):
            route(g, turns=["LEFT"])
        edges = segments(g)
        self.assertTrue(edges["JB"]["verified"])
        self.assertFalse(edges["JC"]["verified"])
        for key in ("JB", "JC"):
            self.assertTrue(edges[key]["exit_confirmed"])
            self.assertTrue(edges[key]["ambiguous"])
            self.assertFalse(edges[key]["available"])

    def test_detour_even_after_other_exit_blocked(self):
        g = another_left()
        g.block(BlockEvent(JOB, "JC", 1, True))
        self.assertEqual(route(g), [("AJ", None), ("JK", "RIGHT"), ("KB", None)])
        with self.assertRaisesRegex(Rejected, "UNREACHABLE"):
            route(g, turns=["LEFT"])

    def test_weak_candidate_does_not_veto_left(self):
        for change in (dict(branch_ref=None), dict(traversal_ref=None), dict(confidence=.64)):
            with self.subTest(change=change):
                g = another_left(**change)
                self.assertFalse(segments(g)["JB"]["ambiguous"])
                self.assertEqual(route(g, turns=["LEFT"]), [("AJ", None), ("JB", "LEFT")])
