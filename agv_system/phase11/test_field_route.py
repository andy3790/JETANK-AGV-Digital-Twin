import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from agv_system.edge.rejoin import _source_policy
from .field_plan import load_plan, parse, topic
from .field_route_choice import MatRoute, left_preview


class RouteTests(unittest.TestCase):
    def setUp(self):
        self.plan = dict(run="trial1", green="LEFT", red="RIGHT")
        self.msg = SimpleNamespace(topic=topic("trial1"), qos=1, retain=False,
                                   payload=json.dumps(self.plan).encode())

    def test_one_shot(self):
        self.assertEqual(parse(self.msg, "trial1"), self.plan)
        for k, value in [("topic", topic("other")), ("qos", 0), ("retain", True),
                         ("payload", b" "*193), ("payload", b'{"run":0,"run":1}')]:
            with self.assertRaises(ValueError):
                parse(SimpleNamespace(**{**vars(self.msg), k: value}), "trial1")
        for changes in [dict(green="RIGHT"), dict(red="LEFT"), dict(red=None),
                        dict(run="trial2"), dict(speed=.4), dict(green=["LEFT"])]:
            self.msg.payload = json.dumps({**self.plan, **changes}).encode()
            with self.assertRaises(ValueError):
                parse(self.msg, "trial1")

    def test_plan_lifetime(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "trial1.route"
            p.write_text(json.dumps(dict(plan=self.plan, accepted_at=5)))
            self.assertEqual(load_plan(p.parent, "trial1", 10), self.plan)
            for t in (4.99, 185, float("nan")):
                with self.assertRaises(ValueError):
                    load_plan(p.parent, "trial1", t)

    def test_left_preview_cannot_start_reverse_or_increase_drive(self):
        event = ("green", "LEFT", 0, 9, 156, 10., 58.)
        self.assertEqual(left_preview((.3, .4), event), (0., .4))
        for pair in (None, (0., 0.), (-.1, .4), (.4, .2), (.3, .41)):
            self.assertEqual(left_preview(pair, event), pair)
        for e in (None, ("green", "STRAIGHT", 1) + event[3:],
                  ("red", "RIGHT", 1) + event[3:], event[:4] + (96, 15., 58.),
                  event[:5] + (50., 58.)):
            self.assertEqual(left_preview((.3, .4), e), (.3, .4))
        for y in range(111, 217, 5):
            for x in range(1, 90):
                a, b = left_preview((.23, .39), event[:4]+(y, x, x+35))
                self.assertTrue(0 <= a <= .23 and b == .39)

    def setup_route(self):
        _source_policy()
        import mat_context as mc
        self.ctx = SimpleNamespace(landmark=None, direction="", trace_bottom=True,
                                   branches=[], crossing=None,
                                   observe=lambda b, m, p, *args: p)
        self.rows = [(y, 75, 140) for y in range(216, 136, -5)]
        self.raw = [(113, y) for y in range(216, 40, -10)]
        features = SimpleNamespace(fork_rows=lambda *_: self.rows, connected_pair=mc.connected_pair,
                                   branch_path=mc.branch_path)
        self.route = MatRoute(self.ctx, features, self.plan)

    def step(self, mark, t, path=None):
        self.ctx.landmark = mark
        return self.route.observe(None, None, self.raw if path is None else path, t, True)

    def test_real_branch_sampler_maps_vehicle_directions(self):
        for g, r, expected in [("LEFT", "RIGHT", [75, 140]), ("STRAIGHT", "STRAIGHT", [140, 75])]:
            self.plan.update(green=g, red=r)
            self.setup_route()
            self.assertEqual(self.step("red", .05), self.raw)
            self.step("orange", .1)
            self.assertEqual(self.step("green", .15), self.raw)
            self.assertEqual(self.step("green", .2)[0][0], expected[0])
            self.step("blue", 1.)
            self.assertEqual(self.step("blue", 1.1), self.raw)
            self.step("red", 1.5)
            self.assertEqual(self.step("red", 1.55)[0][0], expected[1])
            self.assertEqual(self.route.used, {"green", "red"})
            self.ctx.direction = "yellow_through"
            self.assertEqual(self.step("yellow", 1.6), self.raw)

    def test_no_synthetic_arm_or_restart_on_fault(self):
        self.setup_route()
        self.step("orange", 1.)
        self.step("green", 1.1)
        self.assertEqual(self.step("green", 1.3), self.raw)
        self.assertFalse(self.step("green", 1.35, []))
        self.rows = self.rows[:3]
        self.assertEqual(self.step("green", 1.4), self.raw)
        self.step("blue", 2.)
        self.assertEqual(self.step("red", 3.), [])
        self.assertEqual(self.route.fault, "missed_green")
        self.assertEqual(self.step("red", 3.05), [])

    def test_rejoin_does_not_rearm(self):
        self.setup_route()
        self.step("orange", .05)
        self.step("green", .1)
        self.step("green", .15)
        self.assertEqual(self.step("green", .6), self.raw)
        self.assertEqual(self.step("green", .65), self.raw)
        self.step("blue", .9)
        self.step("red", 1.)
        self.assertFalse(self.step("yellow", 1.1))
        self.assertEqual(self.route.fault, "missed_red")
