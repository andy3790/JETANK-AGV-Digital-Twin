"""Synthetic unit tests. No handoff, local web server or hardware required."""

import csv
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from . import check_key, replay, verify_trace
from .__main__ import main
from .evaluation import compare, errors, interpolate, metrics, read_reference
from ..viewer import Viewer


def row(i, t, x=0., yaw=0., valid=True):
    return dict(session_key="synthetic", frame_id=i, capture_mono_s=t,
                x_W=x, y_W=0., yaw_rad=yaw, valid=valid, confidence=1., source="test")


class Evaluation(unittest.TestCase):
    def test_unwrap_and_gaps(self):
        rows = [row(1, 0, yaw=3.1), row(2, .1, x=.2, yaw=-3.1),
                row(3, .2, valid=False), row(4, .3), row(6, .4), row(7, .7)]
        query = np.array([-.1, 0., .05, .1, .15, .2, .25, .3, .35, .5, .7, .8])
        data = interpolate(rows, query)
        np.testing.assert_allclose(data[2], [.1, 0., np.pi])
        self.assertEqual(np.flatnonzero(np.isfinite(data[:, 0])).tolist(), [1, 2, 3, 7, 10])
        with self.assertRaises(ValueError):
            interpolate(rows[::-1], query)

    def test_only_first_pose_aligned(self):
        # A 90 degree rotation, a gap, then a one W residual and a wrapped angle.
        real = np.array([[1., 2., np.pi/2], [1., 3., np.pi/2], [0., 0., 0.], [1., 5., np.pi/2]])
        pred = np.array([[4., 5., 0.], [5., 5., 0.], [np.nan]*3, [6., 5., 2*np.pi-.2]])
        mask = np.array([True, True, False, True])
        stats, runs, data = metrics(np.arange(4), real, pred, mask)
        np.testing.assert_allclose(data, [[0., 0.], [0., 0.], [1., .2]], atol=1e-12)
        self.assertAlmostEqual(stats["p95_W"], .9)
        self.assertEqual(stats["gaps"], 1)
        self.assertEqual(len(runs), 3)
        self.assertEqual(errors(real, pred, ~np.ones(4, bool)).shape, (0, 2))

    def test_reference_and_intersection(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "ref.csv"
            path.write_text("log_mono_s,tracked,real_x_W,real_y_W,real_yaw_rad\n"
                            "10,1,0,0,0\n10.1,0,,,\n10.2,1,0,0,0\n10.3,1,nan,1,0\n")
            t, real = read_reference(path)
        poses = [row(i, stamp, x=float(i)) for i, stamp in enumerate(t)]
        table = StringIO()
        nominal = compare(t, real, {"a": poses, "b": poses[2:]}, table, csv.writer(StringIO()))
        self.assertEqual(nominal["method"]["a"]["n"], 2)
        self.assertEqual(nominal["method"]["a"]["last_W"], 2)
        self.assertFalse(nominal["method"]["a"]["reaches_end"])
        self.assertEqual(nominal["common"]["a"]["n"], 1)
        self.assertEqual(nominal["common"]["b"]["start_log_s"], 10.2)
        table.seek(0)
        for r in csv.DictReader(table):
            if r["scope"].startswith("fixed") or abs(float(r["offset_s"])) == .34:
                self.assertEqual((r["n"], r["mean_W"]), ("0", ""))


class Playback(unittest.TestCase):
    def test_no_bridge_and_mismatch_detection(self):
        viewer = Viewer()
        trace = np.zeros_like(viewer.trajectory)
        prev = None
        for i in range(3):
            pose = row(i, .05*i, .1*i, valid=i != 1)
            frame = dict(pose, valid=True, bgr=np.zeros((224, 224, 3), np.uint8))
            viewer.render_step(frame, pose)
            prev = verify_trace(viewer, trace, prev, frame, pose)
        self.assertEqual(trace[257, 280], 0)
        self.assertEqual(viewer.accumulated_frames, 2)
        with self.assertRaises(ValueError):
            check_key(frame, dict(pose, capture_mono_s=.2))
        with self.assertRaises(ValueError):
            verify_trace(viewer, trace.copy(), prev, frame, dict(pose, x_W=.4))

    def test_no_overwrite(self):
        with TemporaryDirectory() as out, self.assertRaises(FileExistsError):
            replay("e70c5bbb", None, out)

    def test_play_forwards_saved_path(self):
        with patch(__package__ + ".__main__.replay") as run, \
                patch("virtual_track.reconstruction.viewer.__main__.main") as show:
            main(["play", "--session", "f28c3539", "--root", "H", "--out", "result"])
            run.assert_called_once_with("f28c3539", Path("H"), Path("result"), "landmark")
            show.assert_called_once_with(["--session", "f28c3539", "--root", "H", "--poses",
                                          str(Path("result/poses.jsonl"))])
