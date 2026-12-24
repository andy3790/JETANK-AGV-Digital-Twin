import unittest
from .course import STOPS, checked, plan, Trip


class CourseTests(unittest.TestCase):
    def test_auto_and_overrides(self):
        for goal in STOPS:
            s = checked(plan(goal))
            self.assertEqual(s["path"][-1], goal)
            self.assertEqual(s["green"] == "LEFT", goal == "inner")
            self.assertEqual(s["red"] == "RIGHT", goal == "outer")
        self.assertEqual(plan("home", "LEFT", "RIGHT")["path"],
                         ["start", "orange", "green", "inner", "purple", "blue", "red", "outer", "home"])
        for args in [("inner", "STRAIGHT", "RIGHT"), ("outer", "LEFT", "STRAIGHT"),
                     ("orange", "RIGHT", "LEFT"), ("north",)]:
            with self.assertRaises(ValueError):
                plan(*args)
        for update in (dict(red="RIGHT"), dict(path=[]), dict(extra=2)):
            with self.assertRaises(ValueError):
                checked(dict(plan("home"), **update))

    def test_stop_only_after_order_and_settle(self):
        t = Trip(plan("orange"))
        self.assertEqual(t.observe(1, (650, 57)), "wait")
        for n, pt in enumerate([(940, 275), (908, 120), (898, 115), (680, 52), (666, 52)]):
            self.assertEqual(t.observe(2+n*.15, pt), "seen")
        self.assertEqual(t.observe(2.75, (656, 53)), "finish")
        self.assertFalse(t.rest(2.9, (669, 52)))
        for i in range(3):
            self.assertFalse(t.rest(3+i*.15, (652, 52)))
        self.assertFalse(t.rest(3.45, (612, 52)))
        self.assertFalse(t.rest(4.1, (612, 52)))
        for i in range(1, 5):
            ok = t.rest(4.1+i*.15, (611, 52))
        self.assertTrue(ok)

    def test_missed_and_wrong_turn_latch(self):
        t = Trip(plan("inner"))
        for xy in [(940, 270), (852, 110), (650, 60), (332, 167), (291, 251), (282, 287), (280, 320)]:
            for _ in range(2):
                t.observe(0., xy)
        self.assertEqual(t.end, "wrong_branch")
        self.assertEqual(t.observe(3., (345, 278)), "wrong_branch")
        self.assertFalse(t.rest(4., (345, 278)))
