"""Observation regression tests. No camera, motor, weights or logs needed."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from agv_system.edge import Frame
from agv_system.missions.test_junction import LANE, THREE, fork
from mobilenetv2_tools.jetank_ml.motion import candidates, names
from .replay import ForkScan
from .shadow import Observer, Scorer
from .stage import SPEC


class ScoringTests(unittest.TestCase):
    def setUp(self):
        spec = json.loads(SPEC.read_text(encoding="utf8"))
        self.spec = spec
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "scorer.npz"
        self.pack = dict(actions=candidates(spec, (0., 0.))[:, :3], names=names(spec),
                         norm=np.float32(spec["motion"]["normalization"]),
                         limits=[.8, .1, .1], w1=np.zeros((133, 64)), b1=np.zeros(64),
                         w2=np.zeros((64, 3)), b2=np.array([7., 0., 0.]))
        np.savez(self.path, **self.pack)
        self.scorer = Scorer(self.path)
        self.visual = np.zeros((1, 128), np.float32)

    def test_input_order_and_validation(self):
        ego = (.16, -.6)
        np.testing.assert_array_equal(self.scorer.motions(ego), candidates(self.spec, ego))
        for bad in (None, (-.1, 0.), (0., np.nan), (.9, 0.), (0., 3.), (True, 0.)):
            with self.assertRaises((TypeError, ValueError)):
                self.scorer.logits(self.visual, bad)
        for bad in (np.zeros(128), np.full_like(self.visual, np.inf)):
            with self.assertRaises(ValueError):
                self.scorer.logits(bad, ego)
        for key, value in (("names", ["same"]*16), ("norm", np.zeros(5)),
                           ("w2", np.zeros((3, 64))), ("limits", [.7, .1, .1])):
            np.savez(self.path, **{**self.pack, key: value})
            with self.assertRaises(ValueError):
                Scorer(self.path)

    def test_clear_requires_thresholds_even_if_most_likely(self):
        logits = np.array([[7., 0., 0.], [0., 7., 0.], [0., 0., 7.], [2., 0., 0.]]*4)
        self.assertEqual(self.scorer.states(logits).tolist(),
                         ["clear", "blocked", "unknown", "unknown"]*4)
        logits[0, 0] = np.nan
        with self.assertRaises(ValueError):
            self.scorer.states(logits)

    def test_clear_is_observation_only_and_expiry_breaks_continuity(self):
        obs = Observer(self.scorer, (0., 0.))
        frame = Frame("B", 1, 20, THREE)
        _, states, _, _ = obs.observe(frame, self.visual, 219)
        self.assertTrue((states == "clear").all())
        old = obs.area
        self.assertIsNone(obs.observe(frame, self.visual, 220))
        self.assertIsNot(old, obs.area)
        self.assertIsNone(obs.observe(frame, self.visual, 19))
        report = obs.report()
        self.assertEqual(report["counts"]["fresh"], 1)
        self.assertEqual(report["counts"]["stale"], 2)
        self.assertTrue(all(v == {"clear": 1} for v in report["candidates"].values()))
        self.assertFalse(report["motion_authorized"] or report["auto_local"])
        self.assertIsNone(report["measured_motion"])
        self.assertEqual(report["collision_for_control"], "UNKNOWN")
        self.assertEqual(report["physical_stop"], "UNKNOWN")

    def test_fork_preview_tracks_each_command_until_its_own_exit(self):
        for direction, xs in [("LEFT", (74, 96, 112)), ("RIGHT", (150, 128, 112)),
                              ("STRAIGHT", (112, 112, 112))]:
            scan = ForkScan()
            for i, img in enumerate([THREE]*3 + [fork(x) for x in xs], 1):
                scan.step(Frame("B", i, i*50, img), i*50+1, LANE, i <= 3)
            self.assertEqual(len(scan.attempts), 3)
            self.assertEqual([r["command"] for r in scan.attempts if r["phase"] == "REACQUIRED"],
                             [direction])
            self.assertFalse(scan.active)


if __name__ == "__main__":
    unittest.main()
