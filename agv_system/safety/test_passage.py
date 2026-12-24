"""Synthetic decision boundaries and optional read-only 6A pipeline smoke test."""

from dataclasses import replace
import os
import unittest
from unittest.mock import Mock

import numpy as np

from agv_system.areas import AreaObserver
from agv_system.edge import Frame
from agv_system.missions import RouteFix

from .drive import LocalFrame
from .passage import CRUISE, SLOW, Collision, Passage, assess, predict_passage
from .trials import Trial, road


class PassageTests(unittest.TestCase):
    def test_status_boundaries(self):
        g = Trial()
        g.active()
        leg = g.drive.leg
        base = Passage(leg, 7, 300, .08, .6, ("clear",)*16)
        cases = [
            (None, "NOT_AVAILABLE"),
            (replace(base, leg=replace(leg, boot_id="old")), "STALE"),
            (replace(base, leg=replace(leg, drive_epoch=1)), "STALE"),
            (replace(base, frame_id=8), "STALE"),
            (replace(base, capture_ms=299), "STALE"),
            (replace(base, speed_mps=None), "UNKNOWN"),
            (replace(base, speed_mps=True), "UNKNOWN"),
            (replace(base, yaw_rate_rps=None), "UNKNOWN"),
            (replace(base, yaw_rate_rps=float("nan")), "UNKNOWN"),
            (replace(base, states=("clear",)*15), "UNKNOWN"),
            (replace(base, states=("other",)*16), "UNKNOWN"),
            (replace(base, states=("blocked",)*16), "BLOCKED"),
            (base, "CLEAR"),
        ]
        for sample, status in cases:
            self.assertEqual(assess(sample, leg, 7, 300, 499, CRUISE), status)
        for time in (299, 500):
            self.assertEqual(assess(base, leg, 7, 300, time, CRUISE), Collision.STALE)
        self.assertEqual(assess(base, leg, 7, 300, 300, "unmapped"), Collision.UNKNOWN)

    def test_missing_or_uncertain_never_drives_or_blocks_a_graph_edge(self):
        for field in ("missing", "speed", "unknown", "stale", "wrong_leg", "sensor"):
            with self.subTest(field=field):
                g = Trial()
                g.local()
                s = g.sample()
                p = s.passage
                if field == "missing":
                    p = None
                elif field == "speed":
                    p = replace(p, speed_mps=None)
                elif field == "unknown":
                    p = replace(p, states=("unknown",)*16)
                elif field == "stale":
                    p = replace(p, capture_ms=p.capture_ms-1)
                elif field == "wrong_leg":
                    p = replace(p, leg=replace(p.leg, segment_id="X-Z"), states=("blocked",)*16)
                else:
                    s = replace(s, sensor_ok=False)
                g.step(g.t+25, replace(s, passage=p))
                self.assertTrue(g.r.stop)
                self.assertIsNone(g.r.permit)
                self.assertFalse(any(g.drive.motor.pwm))
                self.assertNotIn("SEGMENT_BLOCKED", {e.type for e in g.r.records})

    def test_must_check_the_actual_candidate_even_when_slowing(self):
        g = Trial()
        g.local()
        states = ["clear"] * 16
        states[3] = "blocked"  # v080_w+000 only
        for y in (85, 100, 115):
            s = g.sample(y=y)
            p = replace(s.passage, states=tuple(states))
            self.assertEqual(assess(p, p.leg, p.frame_id, p.capture_ms, p.capture_ms, CRUISE), "CLEAR")
            g.step(g.t+25, replace(s, passage=p))
            if y < 115:
                self.assertTrue(g.r.permit)
        self.assertIsNotNone(g.r.stop)
        self.assertFalse(any(g.drive.motor.pwm))
        event, = [e for e in g.r.records if e.type == "SEGMENT_BLOCKED"]
        self.assertEqual(event.candidate_id, SLOW)

    def test_detector_exception_is_unknown(self):
        g = Trial()
        g.active()
        detector = Mock()
        detector.predict.side_effect = RuntimeError("offline model")
        frame = Frame("B", 1, 200, road(1))
        for speed in (None, .08):
            result = predict_passage(detector, frame, g.drive.leg, speed_mps=speed, yaw_rate_rps=0.)
            self.assertEqual(assess(result, g.drive.leg, 1, 200, 200, CRUISE), "UNKNOWN")
        self.assertIsNone(predict_passage(None, frame, g.drive.leg, speed_mps=.08, yaw_rate_rps=0.))

    @unittest.skipUnless(os.environ.get("JETANK_ROOT"), "read-only 6A weights require JETANK_ROOT")
    def test_pinned_6a_reference_inference_and_mismatch(self):
        import torch
        from agv_system.collision import load_experiment
        from agv_system.collision.model import LATEST

        torch.set_num_threads(2)
        experiment = load_experiment(os.environ["JETANK_ROOT"])
        with np.load(experiment.root / LATEST / "runtime/reference.npz") as ref:
            image = ref["bgr"][0]
        g = Trial()
        g.local()
        leg = g.drive.leg
        observer = AreaObserver()
        frame = Frame("B", 240, 240, image)
        ego = dict(speed_mps=.08, yaw_rate_rps=.6)  # synthetic ego only
        expected = experiment.predict(image, **ego)

        def read(f):
            return LocalFrame.from_frame(
                f, leg, observer=observer, experiment=experiment, **ego,
                locate=lambda o: RouteFix(leg, o.frame_id, o.capture_ms, True),
                sensor_ok=True, path_ok=True)

        s = read(frame)
        o = s.observations
        self.assertEqual(s.passage.states, tuple(expected["states"][0].tolist()))
        g.step(frame.capture_ms, s)
        self.assertEqual(g.s.collision_state, "CLEAR")
        self.assertIsNotNone(g.r.permit)
        g.step(265, read(Frame("B", 265, 265, road(0))))
        self.assertEqual(g.s.collision_state, "BLOCKED")
        self.assertFalse(any(g.drive.motor.pwm))
        self.assertIn("SEGMENT_BLOCKED", {e.type for e in g.r.records})
        for key, value in [("motions", expected["motions"][:, ::-1]),
                           ("states", np.full((1, 16), "clear!")),
                           ("collision_logits", np.full((1, 16, 3), np.nan))]:
            bad = Mock()
            bad.predict.return_value = {**expected, key: value}
            p = predict_passage(bad, frame, leg, **ego)
            self.assertEqual(assess(p, leg, o.frame_id, o.capture_ms, o.capture_ms, CRUISE), "UNKNOWN")
