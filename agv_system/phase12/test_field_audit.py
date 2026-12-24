import unittest

from .course import plan
from .field_audit import qt_result, rest_metrics


class FieldAuditTests(unittest.TestCase):
    def test_full_lap_requires_local_stop_confirmation(self):
        spec = plan("home")
        state = dict(session="s", spec=spec, run="test", live=True, phase="driving",
                     point=None, onboard=True, zero=None, reason="")
        done = dict(state, phase="arrived", reason="finish", zero=True)
        reserved = dict(state, phase="reserved")
        ready = dict(state, phase="ready")
        events = [[0, "PICKED_home", {}, spec], [1, "RESERVE", ready, spec],
                  [2, "GUI", reserved], [3, "START", reserved, spec], [4, "GUI", state],
                  [5, "GUI", dict(state, phase="stopping")], [6, "GUI", done]]
        self.assertEqual(qt_result("test", events, done)[-1], "arrived")
        for change in (dict(onboard=False), dict(zero=None), dict(reason="link")):
            with self.assertRaises(ValueError):
                qt_result("test", events, dict(done, **change))

    def test_in_box_stop_is_not_qt_arrival(self):
        spec = plan("outer")
        final = dict(spec=spec, session="s", run="trial", live=True, zero=True,
                     phase="stopped", point=[1018, 454], reason="lost")
        events = [[0, "PICKED_outer", {}, spec],
                  [1, "RESERVE", dict(final, phase="ready"), spec],
                  [2, "GUI", dict(final, phase="reserved")],
                  [3, "START", dict(final, phase="reserved"), spec],
                  [4, "GUI", dict(final, phase="driving")],
                  [5, "GUI", dict(final, phase="stopping")],
                  [6, "GUI", final.copy()]]
        last = [(i*.14, i, [1018, 434]) for i in range(6)]
        rest = rest_metrics("outer", last)
        self.assertTrue(rest["inside"])
        self.assertEqual((rest["margin_px"], rest["distance_px"]), (22, 17.67))
        self.assertEqual(qt_result("trial", events, final)[-1], "stopped")
        with self.assertRaises(ValueError):
            qt_result("trial", events, dict(final, phase="arrived", reason="finish"))
        events[3][2]["session"] = "other"
        with self.assertRaises(ValueError):
            qt_result("trial", events, final)

    def test_missing_or_unstable_frames_rejected(self):
        last = [(i*.14, i, [380, 594]) for i in range(6)]
        for bad in (last[:-1], last[:-1]+[last[-2]], last[:-1]+[(.7, 5, None)],
                    last[:-1]+[(.7, 5, [396, 594])]):
            with self.assertRaises(ValueError):
                rest_metrics("blue", bad)

    def test_one_sample_outside_is_not_inside(self):
        last = [(i*.14, i, [330, 277]) for i in range(6)]
        last[0] = (0., 0, [322, 277])
        self.assertFalse(rest_metrics("inner", last)["inside"])
