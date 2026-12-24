import unittest

from .approach import FrontTrip, Output
from .tracking import Balance, GreenCenter, trial_options, sample
from types import SimpleNamespace
from ..phase11.lap_window import LapWindow, valid_cruise


class FieldTests(unittest.TestCase):
    def test_only_persistent_green_straight_samples_can_trim(self):
        r = SimpleNamespace(index=2, join=False, fault=None, commands={"green": "STRAIGHT"},
                            event=("green", "STRAIGHT", 1, 20, 211))
        c = GreenCenter()
        def step(t, x=70, pair=(.5, .75), source="distant_fork", clip=False):
            return c.apply(pair, t, r, dict(action="bottom_center", curve_turn=.01),
                           dict(bottom_source=source, bottom_contact=dict(x=x, clipped=clip)))
        pair = (.5, .75)
        self.assertEqual(step(0), pair)
        self.assertEqual(step(.05), pair)
        self.assertEqual(step(.10), (.245, .75))
        self.assertEqual(step(.15, 98), pair)
        self.assertEqual(step(.20, 119.5), pair)
        for p in (None, (-.1, .75), (.75, .5), (.1, .75)):
            self.assertEqual(step(.25, pair=p), p)
        for k in range(3):
            self.assertEqual(step(.30+.05*k, clip=True), pair)
        self.assertEqual(step(.50, source="fork_route_unknown"), pair)
        for k in range(3):
            p = step(.55+.05*k, pair=(.60, 1.))
        self.assertEqual(p, (.26, 1.))
        r.commands["green"] = "LEFT"
        self.assertEqual(step(.7), pair)
        r.commands["green"] = "STRAIGHT"
        r.index = 3
        for k in range(3):
            self.assertEqual(step(3.+.05*k, source="single"), pair)
        r.index = 2
        r.join = True
        for k in range(3):
            self.assertEqual(step(4.+.05*k, source="single"), pair)

    def test_passed_arm_support_expires_on_curve_or_timeout(self):
        c = GreenCenter()
        r = SimpleNamespace(index=2, join=False, fault=None, commands={"green": "STRAIGHT"},
                            event=None)
        def step(t, curve=0.):
            return c.apply((.5, .75), t, r, dict(action="bottom_center", curve_turn=curve),
                           dict(bottom_source="single", bottom_contact=dict(x=80., clipped=False)))
        step(1.)
        r.index = 3
        r.event = ("green", "STRAIGHT", 1, 12, 210)
        step(2.5)
        r.event = None
        step(2.8)
        step(2.85)
        self.assertLess(step(2.9)[0], .5)
        self.assertEqual(step(2.95, .3)[0], .5)
        for t in (3.6, 3.65, 3.7):
            self.assertEqual(step(t)[0], .5)

    def test_normalized_speed(self):
        for n in range(40, 101):
            speed = n/100.
            self.assertTrue(valid_cruise(speed))
            self.assertTrue(LapWindow(speed).accept(3, 1., speed, 0., 1.03))
            self.assertEqual(Output(speed).apply(speed, .1, speed)[0], speed)
            self.assertEqual(FrontTrip("home", speed).limit, speed)
        for value in (.39, .456, 1.001, True, None, float("inf"), float("nan")):
            self.assertFalse(valid_cruise(value))
            for cls in (Output, LapWindow):
                with self.assertRaises(ValueError):
                    cls(value)

    def test_balance_latched(self):
        args = [(.55, .75), 1., -8., "blue", True, True]
        for k, v in enumerate([(-.1, .75), 1.49, 27, "red", False, False]):
            b = Balance()
            self.assertEqual(b.apply(*args), (.75, .75))
            row = args[:]
            row[k] = v
            self.assertEqual(b.apply(*row), row[0])
            self.assertEqual(b.apply(*args), args[0])
        self.assertIsNone(sample(4, {}, {}, None, None)[3])

    def test_require_local_trial_and_automatic_arms(self):
        route = dict(plan=dict(green="STRAIGHT", red="STRAIGHT"), goal="home")
        self.assertIsNone(trial_options(route, .75))
        route["trial"] = "balance"
        self.assertEqual(trial_options(route, .75), "balance")
        with self.assertRaises(ValueError):
            trial_options(route, 1.)
        route["plan"]["green"] = "LEFT"
        with self.assertRaises(ValueError):
            trial_options(route, .75)

    def test_join_needs_actual_markers_and_red_arm(self):
        with self.assertRaises(ValueError):
            FrontTrip("blue", .75, True)
        for arm, expected in (("-", "wrong_branch"), ("red", "finish")):
            t = FrontTrip("home", .75, True)
            for i, color in enumerate(["blue"]*42 + ["red"]*49 + ["yellow"]*44 + ["-"]*66):
                result = t.observe(i*.05, color, arm if i == 80 else "-")
                if result != "seen":
                    break
                t.applied((t.limit, t.limit))
            self.assertEqual(result, expected)
            self.assertEqual(set(t.exits), {"blue", "red", "yellow"})
            self.assertNotIn("green", t.forks)

    def test_wait_for_tracking_before_sample_and_latch(self):
        b = Balance("orange")
        pair = (.68, .75)
        self.assertEqual(b.apply(pair, 1., 8., "orange", True, False), pair)
        for i in range(18):
            self.assertEqual(b.apply(pair, 1. + .005*i, 8., "orange", True, True), pair)
        self.assertEqual(b.apply(pair, 1.1, 8., "orange", True, True), (.75, .75))
        self.assertEqual(b.apply(pair, 1.2, 8., "-", True, True), pair)
        self.assertEqual(b.apply(pair, 1.3, 8., "orange", True, True), pair)

    def test_yellow_approach_is_not_arrival(self):
        t = FrontTrip("home", .75, entry=True)
        self.assertEqual(t.observe(0, "-", "-"), "missing_entry")
        t = FrontTrip("home", .75, entry=True)
        for i, color in enumerate(["yellow"]*40+["-"]*10):
            self.assertEqual(t.observe(i*.05, color, "-"), "seen")
            t.applied((.75, .75))
        self.assertFalse(t.entry)
        self.assertFalse(t.exits)
        self.assertFalse(t.braking)
        self.assertEqual(t.index, 0)
        self.assertGreater(t.origin, 1.4)
