"""Standard library only, including the offline demo and persistence tests."""

from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from agv_system.navigation import BlockEvent, Passage, Rejected, RoadGraph, TURNS, Visit
from agv_system.navigation.demo import JOB, SURVEY, example, position


def route(graph, fix=None, stop="stop-B", turns=TURNS, run=JOB, now=45100):
    plan = graph.preview(run, fix or position(), stop, agv_now_ms=now, supported_turns=turns)
    return [(s["segment_id"], s["turn"]) for s in plan["segments"]]


def visit(i, node=None, **fields):
    v = Visit(visit_id=str(i), frame_id=i, capture_ms=i*50, confidence=.8,
              color="blue", kind="marker", node_id=node, match_ref=f"match-{i}" if node else None)
    return replace(v, **fields)


def leg(i, **fields):
    p = Passage(segment_id=f"s{i}", from_visit=str(i-1), direction="forward", entry="main",
                exit="main", confidence=.8, traversal_ref=f"trace-{i}")
    return replace(p, **fields)


def blank(source="synthetic"):
    graph = RoadGraph("demo", "v1", source)
    graph.begin(JOB)
    return graph


def segments(g):
    return {e["segment_id"]: e for e in g.snapshot()["segments"]}


class ObservationTests(unittest.TestCase):
    def test_equal_color_no_identity_or_implicit_edge(self):
        g = blank()
        self.assertEqual(g.snapshot()["nodes"], [])
        g.observe(JOB, visit(1))
        g.observe(JOB, visit(2))
        g.observe(JOB, visit(3), leg(3))
        self.assertEqual([n["node_id"] for n in g.snapshot()["nodes"]], ["?1", "?2", "?3"])
        self.assertEqual(list(segments(g)), ["s3"])
        self.assertFalse(segments(g)["s3"]["verified"])
        with self.assertRaisesRegex(Rejected, "UNCERTAIN_POSITION"):
            route(g, position(node="?1"))

    def test_independent_revisit_and_identity_conflict(self):
        g = blank()
        a = visit(1, "A", kind="stop", area_id="area", stop_id="one")
        g.observe(JOB, a)
        before = g.snapshot()
        second = replace(a, visit_id="2", frame_id=2, capture_ms=100, match_ref="independent")
        for bad in (second, replace(second, node_id="X"),
                    replace(second, revisit_of="1", stop_id="two"),
                    replace(second, revisit_of="1", match_ref=a.match_ref),
                    replace(second, revisit_of="1", confidence=.4)):
            with self.assertRaises(Rejected):
                g.observe(JOB, bad)
            self.assertEqual(before, g.snapshot())
        g.observe(JOB, replace(second, revisit_of="1"))
        self.assertEqual(g.snapshot()["nodes"][0]["visits"], ["1", "2"])

    def test_no_gap_bridge_or_reordering(self):
        g = blank()
        g.observe(JOB, visit(1, "A"))
        g.observe(JOB, visit(2, "J"))
        for v, p in [(visit(1), None), (visit(3), leg(3, from_visit="1")),
                     (visit(3, capture_ms=100), None), (visit(3), leg(3, turn="LEFT")),
                     (visit(3), leg(3, direction="backwards"))]:
            with self.assertRaises(Rejected):
                g.observe(JOB, v, p)
        self.assertFalse(segments(g))

    def test_no_upgrade_from_weak_or_partial_evidence(self):
        for source, updates in [("replay", {}), ("double", {"direction": None}),
                                ("double", {"confidence": .64}), ("double", {"entry": None}),
                                ("double", {"traversal_ref": None}), ("double", {"arrival_ref": None}),
                                ("double", {"branch_ref": None})]:
            with self.subTest(source=source, updates=updates):
                g = blank(source)
                g.observe(JOB, visit(1, "J", kind="junction"))
                p = leg(2, turn="RIGHT", branch_ref="exit", arrival_ref="stop")
                g.observe(JOB, visit(2, "B", kind="stop", stop_id="stop-B", area_id="b"),
                          replace(p, **updates))
                self.assertFalse(segments(g)["s2"]["verified"])
                with self.assertRaisesRegex(Rejected, "UNREACHABLE"):
                    route(g, position(node="J"))

    def test_repeated_traversal_preserves_runs_and_block(self):
        g = example()
        g.block(BlockEvent(JOB, "AJ", 1, True))
        g.observe(JOB, visit(1, "A", kind="stop", area_id="area-A", stop_id="stop-A",
                             revisit_of="v1"))
        j = visit(2, "J", kind="junction", color=None, revisit_of="v2")
        with self.assertRaisesRegex(Rejected, "SEGMENT_CONFLICT"):
            g.observe(JOB, j, leg(2, segment_id="AJ", direction="reverse"))
        g.observe(JOB, j, leg(2, segment_id="AJ"))
        aj = segments(g)["AJ"]
        self.assertEqual([x["run_id"] for x in aj["evidence"]], ["survey", "job"])
        self.assertTrue(aj["blocked"])

    def test_optional_registered_map_only_decorates(self):
        g = example()
        before = g.snapshot()
        self.assertTrue(all(n["xy_W"] is None for n in before["nodes"]))
        self.assertTrue(all(e["distance_W"] is None for e in before["segments"]))
        scope = dict(environment_id="demo", map_version="v1", registration_ref="aligned")
        for bad in ({"map_version": "v2"}, {"environment_id": "other"},
                    {"xy_W": {"X": [0, 0]}}, {"xy_W": {"A": [0, float("inf")]}},
                    {"distance_W": {"AJ": -1}}, {"distance_W": {"new": 1}}):
            with self.assertRaises(Rejected):
                g.annotate(**(scope | bad))
            self.assertEqual(before, g.snapshot())
        g.annotate(**scope, xy_W={"A": (0, 0), "B": (0, 0)}, distance_W={"AB": .1, "AJ": .7})
        self.assertFalse(segments(g)["AB"]["available"])
        self.assertEqual(route(g), [("AJ", None), ("JB", "LEFT")])
        g.annotate(**scope, xy_W={"A": None}, distance_W={"AJ": None})
        self.assertIsNone(segments(g)["AJ"]["distance_W"])
        self.assertIsNone(g.snapshot()["nodes"][0]["xy_W"])

    def test_approach_is_part_of_the_search_state(self):
        g = blank()
        g.observe(JOB, visit(1, "A", kind="junction"))
        g.observe(JOB, visit(2, "J"), leg(2, turn="LEFT", branch_ref="l", exit="wrong"))
        g.observe(JOB, visit(3, "A", kind="junction", revisit_of="1"))
        g.observe(JOB, visit(4, "J", revisit_of="2"), leg(4, turn="RIGHT", branch_ref="r"))
        g.observe(JOB, visit(5, "B", kind="stop", area_id="area-B", stop_id="stop-B"),
                  leg(5, arrival_ref="arrived"))
        self.assertEqual(route(g), [("s4", "RIGHT"), ("s5", None)])
        with self.assertRaisesRegex(Rejected, "UNREACHABLE"):
            route(g, turns=["LEFT"])


class RoutingTests(unittest.TestCase):
    def setUp(self):
        self.g = example()

    def test_same_color_stop_ids_and_directions(self):
        g = self.g
        self.assertEqual(route(g, position(node="J")), [("JB", "LEFT")])
        reverse = replace(position(JOB, "J", "reverse"), frame_id=901, capture_ms=45030)
        self.assertEqual(route(g, reverse, "stop-A"), [("JA", "RIGHT")])
        at_a = replace(position(), frame_id=902, capture_ms=45060)
        with self.assertRaisesRegex(Rejected, "UNKNOWN_STOP"):
            route(g, at_a, stop="blue")
        with self.assertRaisesRegex(Rejected, "ALREADY_AT_STOP"):
            route(g, at_a, stop="stop-A")

    def test_one_way_and_cycle_cannot_reach_reverse_exit(self):
        for i, node in enumerate(("B", "J", "K")):
            fix = replace(position(node=node), frame_id=900+i, capture_ms=45000+30*i)
            with self.assertRaisesRegex(Rejected, "UNREACHABLE"):
                route(self.g, fix, "stop-A")
        with self.assertRaisesRegex(Rejected, "UNREACHABLE"):
            route(self.g, replace(position(approach="side"), frame_id=903, capture_ms=45090))

    def test_turn_whitelist_and_unknown_shortcut(self):
        self.assertFalse(segments(self.g)["AB"]["verified"])
        self.assertEqual(route(self.g, turns=["RIGHT"]),
                         [("AJ", None), ("JK", "RIGHT"), ("KB", None)])
        with self.assertRaisesRegex(Rejected, "UNSUPPORTED_TURN"):
            route(self.g, turns=["UTURN"])
        with self.assertRaisesRegex(Rejected, "UNREACHABLE"):
            self.g.preview(JOB, position(), "stop-B", agv_now_ms=45000)

    def test_block_reroute_then_no_route_then_clear(self):
        g = self.g
        event = BlockEvent(JOB, "JB", 5, True)
        g.block(event)
        before = g.snapshot()
        g.block(event)
        self.assertEqual(g.snapshot(), before)
        for bad in (replace(event, sequence=4, blocked=False), replace(event, blocked=False),
                    replace(event, segment_id="unknown"), replace(event, run=SURVEY),
                    replace(event, blocked=0), replace(event, sequence=True)):
            with self.assertRaises(Rejected):
                g.block(bad)
        self.assertEqual(route(g), [("AJ", None), ("JK", "RIGHT"), ("KB", None)])
        g.block(BlockEvent(JOB, "KB", 6, True))
        with self.assertRaisesRegex(Rejected, "UNREACHABLE"):
            route(g)
        g.block(replace(event, sequence=7, blocked=False))
        self.assertEqual(route(g), [("AJ", None), ("JB", "LEFT")])

    def test_ambiguous_command_is_not_resolved_by_blocking(self):
        g = self.g
        g.observe(JOB, visit(1, "J", kind="junction", color=None, revisit_of="v2"))
        g.observe(JOB, visit(2, "X"), leg(2, turn="LEFT", branch_ref="exit"))
        g.block(BlockEvent(JOB, "s2", 1, True))
        self.assertTrue(segments(g)["JB"]["ambiguous"])
        with self.assertRaisesRegex(Rejected, "UNREACHABLE"):
            route(g, turns=["LEFT"])

    def test_fresh_current_fix_only(self):
        for bad in (dict(confirmed=False), dict(confirmed=1), dict(capture_ms=44900),
                    dict(capture_ms=45101), dict(node_id="unknown"), dict(frame_id=False),
                    dict(run=replace(JOB, boot_id="old")), dict(run=SURVEY)):
            with self.assertRaises(Rejected):
                route(self.g, replace(position(), **bad))
        self.g.observe(JOB, visit(901, capture_ms=45050))
        with self.assertRaisesRegex(Rejected, "STALE_FIX"):
            route(self.g)

    def test_recheck_never_adopts_an_edited_or_rerouted_preview(self):
        g = self.g
        args = JOB, position(), "stop-B"
        opts = dict(agv_now_ms=45010, supported_turns=TURNS)
        plan = g.preview(*args, **opts)
        self.assertFalse(g.recheck(*args, plan, **opts)["approved"])
        for edited in (dict(segments=[{"segment_id": "AB"}]), dict(map_version="old"),
                       dict(approved=True), dict(stop_id="stop-A")):
            with self.assertRaisesRegex(Rejected, "PREVIEW_CHANGED"):
                g.recheck(*args, plan | edited, **opts)
        g.block(BlockEvent(JOB, "JB", 1, True))
        with self.assertRaisesRegex(Rejected, "PREVIEW_CHANGED"):
            g.recheck(*args, plan, **opts)

    def test_map_switch_and_new_job_need_new_fix(self):
        g = self.g
        g.end(JOB)
        for bad in (JOB, replace(JOB, map_version="v2"), replace(JOB, environment_id="else")):
            with self.assertRaises(Rejected):
                g.begin(bad)
        new = replace(JOB, run_id="new")
        g.begin(new)
        with self.assertRaisesRegex(Rejected, "FIX_MISMATCH"):
            route(g, run=new)
        with self.assertRaisesRegex(Rejected, "NON_ADJACENT"):
            g.observe(new, visit(1), leg(1, from_visit="v9"))
        self.assertEqual(route(g, position(new), run=new)[0], ("AJ", None))
        other = RoadGraph("demo", "v2", "synthetic")
        v2 = replace(new, map_version="v2")
        other.begin(v2)
        with self.assertRaisesRegex(Rejected, "UNCERTAIN_POSITION"):
            route(other, position(v2), run=v2)

    def test_save_reload_reconcile_and_display_isolation(self):
        g = self.g
        g.block(BlockEvent(JOB, "JB", 1, True))
        g.annotate(environment_id="demo", map_version="v1", registration_ref="pose",
                   xy_W={"J": [1, 2]}, distance_W={"JB": .9})
        g.observe(JOB, visit(1))
        snapshot = g.snapshot()
        snapshot["segments"].clear()
        self.assertTrue(segments(g))
        with TemporaryDirectory() as d:
            path = Path(d) / "graph.json"
            g.save(path)
            restored = RoadGraph.load(path)
            self.assertEqual(restored.snapshot(), g.snapshot())
            with self.assertRaisesRegex(Rejected, "RECONCILE_RUN"):
                route(restored)
            with self.assertRaises(Rejected):
                restored.reconcile(SURVEY)
            restored.reconcile(JOB)
            with self.assertRaisesRegex(Rejected, "NON_ADJACENT"):
                restored.observe(JOB, visit(2), leg(2))
            self.assertEqual(route(restored), route(g))
            restored.end(JOB)
            restored.save(path)
            self.assertEqual(RoadGraph.load(path).snapshot(), restored.snapshot())
            path.write_text(json.dumps(g.snapshot()), encoding="utf-8")
            with self.assertRaisesRegex(Rejected, "INVALID_SCHEMA"):
                RoadGraph.load(path)
