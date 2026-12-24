import unittest

from .approach import FrontTrip, Output
from .session import Mission


class OnboardTests(unittest.TestCase):
    def test_local_mission_no_position_channel(self):
        from .course import plan
        m = Mission("local", 0, True, .75)
        for now, op in ((.1, "reserve"), (.2, "start"), (1.2, "echo")):
            s = m.report(now)
            m.command(dict(op=op, session=s["session"], owner="a"*32, seq=s["seq"],
                           token=s["token"], spec=plan("blue")), now)
        m.tick(1.6)
        self.assertEqual(m.phase, "driving")
        self.assertIsNone(m.observed)
        m.tick(2.5)
        self.assertEqual(m.reason, "link")

    def test_approach_order_and_latched_stop(self):
        trip = FrontTrip("blue", .75)
        motor = Output(.75)
        speeds = []
        i = 0
        for color, count in (("orange", 56), ("-", 20), ("green", 61), ("-", 8),
                             ("blue", 120), ("red", 80)):
            for _ in range(count):
                i += 1
                status = trip.observe(i*.05, color, "green" if i == 132 else "-")
                if status != "seen":
                    break
                pair = motor.apply(.75, .68, trip.limit)
                trip.applied(pair)
                speeds.append(pair[0])
            if status != "seen":
                break
        self.assertEqual(status, "finish")
        self.assertEqual(max(speeds), .75)
        self.assertEqual(speeds[-1], .28)
        self.assertEqual(trip.observe(i*.05+1, "yellow", "-"), "finish")

    def test_no_marker_means_no_arrival(self):
        trip = FrontTrip("orange", .75)
        for i in range(400):
            trip.observe(i*.05, "orange" if i < 3 else "red", "-")
            trip.applied((.4, .4))
            self.assertEqual(trip.limit, .75)
        self.assertEqual(trip.end, "missed_gate")

    def test_fork_curve_and_stale(self):
        governor = Output(.75)
        for pair in ((.75, .75), (.11, .75), (.75, -.18), (.2, .1)):
            self.assertEqual(governor.apply(*pair, .75), pair)
        self.assertEqual(governor.apply(.75, .375, .28), (.28, .14))
        for pair in ((.76, .45), (.75, -.19)):
            with self.assertRaises(ValueError):
                governor.apply(*pair, .75)
        with self.assertRaises(ValueError):
            Output(.4).apply(.41, .3, .4)
        trip = FrontTrip("red", .4)
        trip.observe(1., "-", "-")
        self.assertEqual(trip.observe(1.21, "-", "-"), "stale")
