import unittest

from .trial_window import TrialWindow
from .field_audit import audit


class TrialTests(unittest.TestCase):
    def test_finite_window(self):
        w = TrialWindow()
        for i in range(42):
            self.assertTrue(w.accept(8+i, 1+.06*i, .24, .231, 1.08+.06*i))
        self.assertFalse(w.accept(50, 3.52, .24, .231, 3.60))
        self.assertTrue(w.closed)
        self.assertEqual(w.count, 42)

    def test_bad_sample_is_terminal(self):
        for frame, stamp, l, r, now in [
                (8, 1.06, .24, .22, 1.14), (10, 1.06, .24, .22, 1.14),
                (9, 1., .24, .22, 1.14), (9, 1.15, .24, .22, 1.14),
                (9, 1.06, .24, .22, 1.21), (9, 1.06, 0., 0., 1.14),
                (9, 1.06, .301, .22, 1.14), (9, 1.06, -.1, .2, 1.14),
                (9, 1.06, float("nan"), .2, 1.14), (9, 1.06, .2, .2, 1.08)]:
            with self.subTest(sample=(frame, stamp, l, r, now)):
                w = TrialWindow()
                self.assertTrue(w.accept(8, 1., .24, .23, 1.08))
                self.assertFalse(w.accept(frame, stamp, l, r, now))
                self.assertFalse(w.accept(9, 1.06, .24, .23, 1.14))

    def test_total_time_and_previous_image_limit(self):
        w = TrialWindow()
        self.assertTrue(w.accept(7, 1., .24, .23, 1.08))
        self.assertTrue(w.accept(8, 1.09, .24, .23, 1.17))
        self.assertFalse(w.accept(9, 1.18, .24, .23, 1.30))
        w = TrialWindow()
        self.assertTrue(w.accept(7, 1., .24, .23, 1.13))
        self.assertFalse(w.accept(8, 1.12, .24, .23, 1.201))


class AuditTests(unittest.TestCase):
    frames = ("PREVIEW 5 tracking (0.3, 0.29) 75.2 3\n"
              "PREVIEW 6 tracking (0.3, 0.28) 77.8 4\n"
              "PREVIEW 7 tracking (0.3, 0.27) 80.2 5")
    rows = [("stop_returned", "startup", None, None, 1., 0., 0., None),
            ("set_motors_returned", "fresh_command", 5, 2., 2.08, .3, .29, 2.2),
            ("set_motors_returned", "fresh_command", 6, 2.06, 2.14, .3, .28, 2.26),
            ("stop_returned", "worker_exit", 6, 2.06, 2.17, 0., 0., None)]

    def test_surplus_preview_is_not_a_motor_update(self):
        summary = audit(self.frames, "TRACE " + repr(self.rows))
        self.assertEqual(summary["updates"], 2)
        self.assertEqual(summary["preview_only_after_last"], 1)
        self.assertEqual(summary["elapsed_to_stop_return_ms"], 90)
        self.assertIsNone(summary["physical_braking_ms"])

    def test_unconfirmed_timing_and_mismatched_predictions(self):
        data = "TRACE " + repr(self.rows)
        for camera, trace in [(self.frames, "TRACE " + repr(self.rows[:-1])),
                              (self.frames, data.replace("2.17", "2.27")),
                              (self.frames, data.replace("worker_exit", "lease_expired")),
                              (self.frames.replace("0.29", "0.24"), data),
                              (self.frames.replace("PREVIEW 5", "PREVIEW 4"), data)]:
            with self.assertRaises(ValueError):
                audit(camera, trace)
