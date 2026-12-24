"""Synthetic poses, tracking failures and calibration isolation."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from . import convert, evaluate, tracking
from ._prepare import camera
from ._score import _external


def frame(i):
    return dict(session_key="synthetic", frame_id=i, capture_mono_s=100. + .1*i)


def ok(i, epoch=0):
    return dict(frame(i), state="OK", map_epoch=epoch, Tcw=np.eye(3, 4).tolist())


class Conversion(unittest.TestCase):
    def test_settings(self):
        fs = cv2.FileStorage(camera()[0], cv2.FILE_STORAGE_MEMORY | cv2.FILE_STORAGE_READ)
        self.assertEqual(fs.getNode("Camera.type").string(), "KannalaBrandt8")
        for name, expected in zip(("fx", "fy", "cx", "cy", "k1", "k2", "k3", "k4"),
                                  (127.609241, 169.040813, 111.5, 111.5, 0, 0, 0, 0)):
            self.assertAlmostEqual(fs.getNode("Camera1." + name).real(), expected)
        self.assertEqual(fs.getNode("Camera.RGB").real(), 0)
        fs.release()

    def test_camera_motion(self):
        # World axes are forward, left, up. A left turn points the camera north.
        p = np.deg2rad(56.20118)
        c, s = np.cos(p), np.sin(p)
        first = np.array([[0., -1., 0.], [-s, 0., -c], [c, 0., -s]])
        second = np.array([[1., 0., 0.], [0., -s, -c], [0., c, -s]])
        obs = []
        for i, (r, center) in enumerate([(first, [2, 3, 5]), (second, [6, 2, 5])]):
            obs.append(dict(ok(i), Tcw=np.column_stack([r, -r @ center]).tolist()))
        row = convert([frame(0), frame(1)], obs)[1]
        np.testing.assert_allclose([row["camera_x"], row["camera_y"], row["yaw_rad"]],
                                   [4., -1., np.pi/2])

    def test_recovery(self):
        frames = [frame(i) for i in range(8)]
        obs = [dict(frame(0), state="NOT_INITIALIZED"), ok(1),
               dict(frame(2), state="RECENTLY_LOST"), dict(frame(3), state="LOST"),
               ok(4), ok(6), ok(7, 1)]
        rows = convert(frames, obs)
        self.assertEqual(rows[5]["reason"], "missing_result")
        self.assertEqual(rows[7]["reason"], "disconnected_map")
        stats = tracking(rows)
        self.assertAlmostEqual(stats["initialization_s"], .1)
        self.assertEqual((stats["loss_count"], stats["recoveries"]), (3, 2))
        self.assertAlmostEqual(stats["losses"][0]["recovery_s"], .2)
        self.assertIsNone(stats["losses"][-1]["recovery_s"])

    def test_no_initialization(self):
        rows = convert([frame(i) for i in range(3)],
                       [dict(ok(0), Tcw=None), dict(ok(1), Tcw=np.zeros((3, 4))),
                        dict(ok(2), Tcw=np.full((3, 4), np.nan))])
        self.assertIsNone(tracking(rows)["initialization_s"])
        self.assertEqual(tracking(rows)["loss_count"], 0)
        self.assertEqual(tracking(rows)["invalid_reasons"]["invalid_Tcw"], 3)

    def test_wrong_trial_or_order(self):
        for obs in ([ok(1), ok(0)], [ok(0), ok(0)], [dict(ok(0), session_key="other")],
                    [dict(ok(0), capture_mono_s=0)], [ok(3)], [None], [dict(ok(0), map_epoch=None)]):
            with self.assertRaises(ValueError):
                convert([frame(0), frame(1)], obs)

    def test_result_contract(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            path = folder / "run.json"
            meta = dict(manifest_sha256="m", settings_sha256="s")
            run = dict(meta, kind="synthetic", frames=[ok(0)])
            path.write_text(json.dumps(run))
            with self.assertRaises(ValueError):
                _external(path, dict(meta, settings_sha256="wrong"), [frame(0)], folder)
            _, status = _external(path, meta, [frame(0)], folder)
            self.assertIsNone(status["runtime"])
            self.assertEqual(status["tracking"]["valid"], 1)

    def test_runtime_adapter_with_mock_metadata(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            path = folder / "run.json"
            meta = dict(manifest_sha256="m", settings_sha256="s")
            run = dict(meta, kind="orb_slam3_monocular_fisheye", frames=[ok(0)],
                       device="mock", build="mock", vocabulary_sha256="0"*64,
                       elapsed_s=0, peak_rss_MiB=1)
            path.write_text(json.dumps(run))
            with self.assertRaises(ValueError):
                _external(path, meta, [frame(0)], folder)
            run["elapsed_s"] = .5
            path.write_text(json.dumps(run))
            _, status = _external(path, meta, [frame(0)], folder)
            self.assertEqual(status["runtime"]["fps"], 2.)


class Split(unittest.TestCase):
    def setUp(self):
        self.t = np.array([frame(i)["capture_mono_s"] for i in range(81)])
        a = np.linspace(0, 4., len(self.t))
        self.real = np.column_stack((a, .1*a, a))
        self.base, self.orb = [], []
        for i, (x, y, yaw) in enumerate(self.real):
            self.base.append(dict(frame(i), x_W=x, y_W=y, yaw_rad=yaw, valid=i != 55))
            pos = (complex(x, y) + complex(.1487384, .003786) * np.exp(1j*yaw))
            z = (pos - (1+2j)) / (3 * np.exp(.4j))
            self.orb.append(dict(frame(i), camera_x=z.real, camera_y=z.imag,
                                 yaw_rad=np.angle(np.exp(1j*(yaw-.4))), valid=True))

    def run_eval(self):
        return evaluate(self.t, self.real, {"landmark": self.base}, self.orb)

    def test_lever_scale_and_gaps(self):
        result = self.run_eval()
        fit = result["methods"]["orb"]["alignment"]
        self.assertAlmostEqual(fit["scale"], 3.)
        self.assertEqual(result["calibration_n"], 50)
        self.assertEqual(result["evaluation_n"], 31)
        pair = result["pairwise"]["landmark"]
        self.assertEqual(pair["orb_in_baseline_gaps"]["n"], 1)
        self.assertEqual(pair["orb"]["n"], 30)
        self.assertLess(pair["orb"]["mean_W"], 1e-10)
        self.assertLess(pair["orb"]["mean_rad"], 1e-10)

    def test_future_cannot_change_fit(self):
        before = self.run_eval()
        self.real[50:, 0] += 2.
        result = self.run_eval()
        orb = result["methods"]["orb"]
        self.assertEqual(orb["alignment"], before["methods"]["orb"]["alignment"])
        self.assertAlmostEqual(orb["held_out"]["mean_W"], 2.)
        self.assertNotEqual(result["diagnostic_only_full_orb"], before["diagnostic_only_full_orb"])

    def test_degenerate_and_late_start(self):
        for row in self.orb[:50]:
            row.update(camera_x=1., camera_y=1.)
        self.assertIsNone(self.run_eval()["methods"]["orb"]["alignment"])
        for row in self.orb[:50]:
            row["valid"] = False
        result = self.run_eval()
        self.assertEqual(result["methods"]["orb"]["observable"], 31)
        self.assertEqual(result["methods"]["orb"]["held_out"]["n"], 0)
        self.assertIsNone(result["methods"]["orb"]["held_out"]["mean_W"])
        self.assertEqual(result["diagnostic_only_full_orb"]["in_sample"]["n"], 31)

    def test_no_endpoint_or_interpolation_over_loss(self):
        self.orb[56]["valid"] = self.orb[-1]["valid"] = False
        self.t[56] += .03
        row = self.run_eval()["methods"]["orb"]["held_out"]
        self.assertEqual(row["missing"], 2)
        self.assertIsNone(row["endpoint_W"])
        self.assertIsNotNone(row["last_W"])
