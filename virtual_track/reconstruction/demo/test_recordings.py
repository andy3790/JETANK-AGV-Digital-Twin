"""Opt-in checks against the existing replay bundles and read-only recordings."""

from base64 import b64decode
import csv
from hashlib import sha256
from http.client import HTTPConnection
import json
import os
from pathlib import Path
from threading import Thread
import unittest

import cv2
import numpy as np

from ..viewer._sources import recording_controller
from ..viewer._web import make_server
from . import LATEST, METHODS, digest
from .evaluation import REFERENCE, SHIFTS


@unittest.skipUnless(os.getenv("JETANK_HANDOFF") and os.getenv("JETANK_1E_RESULTS"),
                     "needs JETANK_HANDOFF and JETANK_1E_RESULTS")
class Recordings(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(1)
        cls.out = Path(os.environ["JETANK_1E_RESULTS"])
        cls.root = Path(os.environ["JETANK_HANDOFF"])

    def test_saved_viewer(self):
        summary_path = self.out / "latest" / "summary.json"
        batch = json.loads(summary_path.read_text(encoding="utf-8"))["sessions"]
        for key, n in LATEST.items():
            with self.subTest(key=key):
                out = self.out / "latest" / key
                self.assertEqual(digest(out / "summary.json"), batch[key]["summary_sha256"])
                self.assertEqual(sum(batch[key]["pair_reasons"].values()), n - 1)
                self.assertEqual(sum(batch[key]["travel_direction"].values()), n)
                report = json.loads((out / "summary.json").read_text(encoding="utf-8"))
                path = out / "poses.jsonl"
                self.assertEqual(digest(path), report["poses_sha256"])
                self.assertEqual(report["trace_checks"], n)
                self.assertEqual(report["method"], "landmark")
                controller = recording_controller(key, self.root, path, report["map_span_W"])
                self.addCleanup(controller.close)
                self.assertEqual(controller.frame_count, n)
                shots = report["screenshots"]
                for shot, index in zip(shots, [-1, 0, n//2-1, n-1], strict=True):
                    image = controller.seek(index)
                    self.assertEqual(digest(out / shot["file"]), shot["sha256"])
                    self.assertEqual(sha256(image.tobytes()).hexdigest(), shot["bgr_sha256"])
                    self.assertEqual(controller.viewer.status, shot["status"])
                self.assertEqual(sha256(controller.viewer.trajectory.tobytes()).hexdigest(),
                                 report["trace_sha256"])
                if key == "1c1de966":
                    self.assertEqual(report["counts"]["track_lost"], n)
                    self.assertEqual(report["centerline_pixels"], 0)
                    self.assertEqual(report["events"][0]["cause"], "track_lost")
                if key == "99dbb124":
                    self.assertEqual(report["counts"]["road_mapped"], 0)
                    self.assertFalse(controller.viewer.status["robot_visible"])
                if key in ("e70c5bbb", "f28c3539"):
                    self.assertEqual(report["counts"]["road_mapped"], n)
                    self.check_rewind(controller, shots[1])
                controller.close()

    def check_rewind(self, controller, first):
        with make_server(controller) as server:
            thread = Thread(target=server.handle_request, daemon=True)
            server.timeout = 10
            thread.start()
            conn = HTTPConnection("127.0.0.1", server.server_port, timeout=10)
            try:
                conn.request("POST", "/api/seek", '{"index":0}', {"Content-Type": "application/json"})
                response = conn.getresponse()
                self.assertEqual(response.status, 200)
                payload = json.loads(response.read())
                self.assertFalse(payload["mock_provider"])
                pixels = cv2.imdecode(np.frombuffer(b64decode(payload["png"]), np.uint8), 1)
                self.assertEqual(sha256(pixels.tobytes()).hexdigest(), first["bgr_sha256"])
            finally:
                conn.close()
                thread.join(10)

    def test_comparison(self):
        out = self.out / "comparison"
        report = json.loads((out / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(digest(REFERENCE), report["reference_sha256"])
        for trial in ("clip", "session"):
            result = report["trials"][trial]
            for name in ("samples", "errors"):
                path = out / f"{trial}-{name}.csv"
                self.assertEqual(digest(path), result[name + "_sha256"])
            with (out / f"{trial}-errors.csv").open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), len(SHIFTS)*len(METHODS)*4)
            for row in rows:
                self.assertEqual(int(row["n"]) + int(row["missing"]), 453)
                self.assertEqual(bool(row["last_W"]), int(row["n"]) > 0)
            for method in METHODS:
                self.assertEqual(digest(out / f"{trial}-{method}.jsonl"),
                                 result["poses"][method]["sha256"])
            nominal = result["nominal"]
            self.assertEqual({v["n"] for v in nominal["common"].values()},
                             {88 if trial == "clip" else 0})
            self.assertEqual([nominal["method"][m]["n"] for m in METHODS],
                             [453, 88, 284, 284] if trial == "clip" else [453, 0, 0, 0])
            self.assertEqual(nominal["method"]["fused"], nominal["method"]["landmark"])
            self.assertAlmostEqual(nominal["method"]["pwm"]["last_W"], 0.22717579)
