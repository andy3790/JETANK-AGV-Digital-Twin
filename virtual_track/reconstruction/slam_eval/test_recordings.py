"""Opt-in replay checks against the frozen 1E recording results."""
import csv
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from ..demo import check_key, digest
from ..demo.evaluation import REFERENCE
from ..replay import Session
from . import iter_images, score
from ._prepare import TRIALS


def read(path):
    return json.loads(path.read_bytes())


@unittest.skipUnless(all(os.environ.get(k) for k in
                         ("JETANK_HANDOFF", "JETANK_1E_RESULTS", "JETANK_1X_RESULTS")),
                     "requires archived 1E and prepared/scored 1X recordings")
class Recordings(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.out = Path(os.environ["JETANK_1X_RESULTS"])
        cls.base = Path(os.environ["JETANK_1E_RESULTS"])
        for name, sha in (
            ("comparison", "200019eaa99019edbc1a89cc2aea3f08de66edf420ab5492e026f5e4d54708b5"),
            ("latest", "3b7587e419fdb30745870cd78e5baf031236baafa17ec23140c2841f70588b62"),
        ):
            if digest(cls.base / name / "summary.json") != sha:
                raise ValueError("unexpected 1E summary")

    def test_bgr_clock(self):
        count = 0
        for trial, (key, first, last) in TRIALS.items():
            with self.subTest(trial=trial):
                folder = self.out / "prepared" / trial / "input"
                session = Session(key, root=os.environ["JETANK_HANDOFF"])
                original = (r for r in session.iter_frames() if r["frame_id"] >= first)
                for i, row, (identity, image) in zip(range(first, last+1), original,
                                                     iter_images(folder), strict=True):
                    self.assertEqual(set(identity), {"session_key", "frame_id", "capture_mono_s"})
                    self.assertEqual(identity["frame_id"], i)
                    check_key(row, identity)
                    self.assertTrue(np.array_equal(image, row["bgr"]))
                    count += 1
        self.assertEqual(count, 7114)

    def test_frozen_poses(self):
        count = 0
        for trial in TRIALS:
            folder = self.out / "prepared" / trial
            info = read(folder / "summary.json")
            scores = read(self.out / "scores" / trial / "summary.json")
            self.assertEqual(scores["bundle_sha256"], digest(folder / "summary.json"))
            self.assertIsNone(scores["orb"])
            for method, expected in info["pose_sha256"].items():
                if trial in ("session", "clip"):
                    baseline = self.base / "comparison" / f"{trial}-{method}.jsonl"
                else:
                    baseline = self.base / "latest" / trial / "poses.jsonl"
                    self.assertIsNone(scores["position"])
                self.assertEqual(digest(baseline), expected)
                self.assertEqual(digest(folder / f"{method}.jsonl"), expected)
                count += 1
        self.assertEqual(count, 14)

    def test_synthetic_result_on_clip_clock(self):
        folder = self.out / "prepared" / "clip"
        info = read(folder / "summary.json")
        run = dict(kind="synthetic", frames=[], **info["export"])
        with (folder / "input/frames.jsonl").open(encoding="utf-8") as stream:
            for i, line in enumerate(stream):
                if i == 32:
                    continue
                f = json.loads(line)
                identity = {k: f[k] for k in ("frame_id", "session_key", "capture_mono_s")}
                state = "NOT_INITIALIZED" if i < 5 else "LOST" if 230 <= i <= 240 else "OK"
                z = (f["capture_mono_s"] - info["export"]["start_s"]) * .01
                run["frames"].append(dict(identity, state=state, map_epoch=int(i >= 490),
                                          Tcw=[[1, 0, 0, 0], [0, 1, 0, z], [0, 0, 1, -z]]))
        with TemporaryDirectory(dir=self.out) as temp:
            path = Path(temp) / "synthetic-clip.json"
            path.write_text(json.dumps(run), encoding="utf-8")
            report = score(folder, Path(temp) / "score", path)
            stats = report["orb"]["tracking"]
            self.assertEqual(report["orb"]["kind"], "synthetic")
            self.assertIsNone(report["orb"]["runtime"])
            self.assertEqual(stats["first_valid_id"], 1733)
            self.assertEqual((stats["valid"], stats["loss_count"], stats["recoveries"]), (473, 3, 2))
            self.assertEqual(stats["invalid_reasons"]["disconnected_map"], 23)
            self.assertEqual(report["position"]["pairwise"]["landmark"]["orb_in_baseline_gaps"]["n"], 169)

    def test_held_out_matches_frozen_individual_samples(self):
        for trial in ("session", "clip"):
            scores = read(self.out / "scores" / trial / "summary.json")
            self.assertEqual(scores["reference_sha256"], digest(REFERENCE))
            pos = scores["position"]
            self.assertEqual((pos["calibration_n"], pos["evaluation_n"]), (100, 353))
            path = self.base / "comparison" / f"{trial}-samples.csv"
            with path.open(encoding="utf-8", newline="") as stream:
                rows = [r for r in csv.DictReader(stream)
                        if r["scope"] == "method" and float(r["log_mono_s"]) >= pos["start_s"] + 5]
            for method, data in pos["methods"].items():
                stats = data["held_out"]
                for unit in ("W", "rad"):
                    values = [float(r["error_" + unit]) for r in rows if r["method"] == method]
                    self.assertEqual(stats["n"], len(values))
                    if values:
                        self.assertAlmostEqual(stats["mean_" + unit], np.mean(values), places=10)
                        self.assertAlmostEqual(stats["p95_" + unit], np.percentile(values, 95), places=10)
                    else:
                        self.assertIsNone(stats["mean_" + unit])
