"""Only a synthetic clock, in-memory output and fictional measurements."""
from io import StringIO
from pathlib import Path
import unittest

from .braking import summarize
from .preflight import run


class StopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = run()
        cls.cases = cls.report["cases"]

    def test_one_owner_zero_on_trigger_no_restart(self):
        self.assertEqual(len(self.cases), 13)
        for r in self.cases.values():
            self.assertTrue(r["duplicate_owner_rejected"])
            self.assertGreater(min(r["initial_mock_pwm"]), 0)
            self.assertEqual(r["trigger_ms"], r["zero_write_ms"])
            self.assertFalse(r["restarted"])
        self.assertIsNone(self.report["measured_braking_mm"])
        self.assertEqual(self.report["physical_stop"], "UNKNOWN")
        self.assertFalse(self.report["motion_authorized"] or self.report["auto_local"])

    def test_manual_protection(self):
        for case, state in (("release", "MANUAL_READY"), ("input_expiry", "MANUAL_READY"),
                            ("operator", "STANDBY"), ("press_and_stop", "STANDBY"),
                            ("disconnect", "LINK_LOST"), ("obstacle", "BLOCKED"),
                            ("lock", "STOP_LOCKED"), ("lock_error", "FAULT")):
            self.assertEqual(self.cases[case]["state"], state)
            self.assertEqual(self.cases[case]["motor_output"], "ZERO_CONFIRMED")

    def test_stop_deadline_is_exclusive(self):
        timely = self.cases["reply_299"]
        self.assertEqual(timely["decision_ms"] - timely["trigger_ms"], 299)
        self.assertEqual(timely["motor_output"], "ZERO_CONFIRMED")
        for case in ("reply_300", "wrong_id", "missing", "failed"):
            row = self.cases[case]
            self.assertEqual((row["state"], row["motor_output"]), ("FAULT", "UNKNOWN"))
            self.assertEqual(row["decision_ms"] - row["trigger_ms"], 1 if case == "failed" else 300)


TEMPLATE = Path(__file__).with_name("braking.csv").read_text(encoding="utf8").strip()
SAMPLE = "a,synthetic,mat,release,100,105,190,180,0.1,6,fixture"


def read(*rows):
    return summarize(StringIO("\n".join((TEMPLATE, *rows))))


class BrakingTests(unittest.TestCase):
    def test_template_has_no_fabricated_trials(self):
        empty = read()
        self.assertFalse(empty["trials"] or empty["groups"] or empty["motion_authorized"])
        self.assertIsNone(empty["source"])

    def test_zero_reply_does_not_imply_physical_stop(self):
        result = read("a,synthetic,mat,release,100,105,115,,,,")
        self.assertEqual(result["observed_stops"], 0)
        group = result["groups"][0]
        self.assertEqual(group["request_to_ack_ms"]["median"], 15)
        self.assertIsNone(group["request_to_body_ms"])
        self.assertIsNone(group["travel_mm"])

    def test_independent_timing_and_separate_groups(self):
        result = read(SAMPLE, "b,synthetic,mat,release,0,5,,120,0.1,12,fixture",
                      "c,synthetic,mat,release,0,5,30,190,0.2,25,fixture")
        self.assertEqual(result["observed_stops"], 3)
        first, second = result["groups"]
        self.assertEqual(first["request_to_ack_ms"], dict(n=1, median=90, maximum=90))
        self.assertEqual(first["request_to_body_ms"]["median"], 100)
        self.assertEqual(first["travel_mm"]["median"], 9)
        self.assertEqual(second["travel_mm"]["maximum"], 25)
        self.assertFalse(result["motion_authorized"])

    def test_missing_or_inconsistent_evidence(self):
        for data in [(SAMPLE, SAMPLE), (SAMPLE, "b,field,mat,operator,100,110,180,,,,"),
                     (SAMPLE.replace("fixture", ""),), (SAMPLE.replace("180", "99"),),
                     (SAMPLE.replace("180", ""),), (SAMPLE.replace("190", "nan"),),
                     (SAMPLE.replace("190", "101"),), (SAMPLE.replace("0.1", "-0.1"),),
                     (SAMPLE + ",extra",), ("bad",)]:
            with self.assertRaises(ValueError):
                read(*data)


if __name__ == "__main__":
    unittest.main()
