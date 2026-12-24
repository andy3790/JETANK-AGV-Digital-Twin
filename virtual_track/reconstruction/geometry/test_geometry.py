"""Synthetic checks. No calibration scripts, simulator, or archive required."""

import json
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from virtual_track.reconstruction.geometry import _motion, _projection, estimate_pair, pixels_to_body
from virtual_track.reconstruction.geometry.evaluate import _summarize


# Independent reference for the checked-in field profile, using OpenCV's fisheye API.
K = np.array([[127.609241, 0, 111.5], [0, 169.040813, 111.5], [0, 0, 1]])
PITCH = np.deg2rad(56.20118)
S, C = np.sin(PITCH), np.cos(PITCH)
HEIGHT = 0.0962127 - 0.003
FORWARD, LEFT = 0.1487384, 0.003786
UV = np.indices((224, 224), dtype=float)[::-1].transpose(1, 2, 0).copy()


def reference_floor():
    rays = cv2.fisheye.undistortPoints(UV, K, np.zeros(4))
    sx, sy = rays.transpose(2, 0, 1)
    distance = HEIGHT / (S + C * sy)
    return FORWARD + distance * (C - S * sy), LEFT - distance * sx


class ProjectionTests(unittest.TestCase):
    def test_full_image_round_trip(self):
        uv = UV.reshape(-1, 2)
        xy, valid = pixels_to_body(uv)
        self.assertEqual(xy.shape, uv.shape)
        self.assertEqual(valid.shape, (len(uv),))
        self.assertEqual(valid.dtype, np.bool_)
        x, y = reference_floor()
        near = np.hypot(x - FORWARD, y - LEFT) <= 0.35
        np.testing.assert_array_equal(valid, near.ravel())
        np.testing.assert_allclose(xy[valid], np.column_stack((x[near], y[near])), atol=1e-10)
        self.assertTrue(np.isnan(xy[~valid]).all())
        np.testing.assert_allclose(_projection._body_to_pixels(xy[valid]), uv[valid], atol=1e-9)

    def test_center_symmetry_and_axes(self):
        xy, valid = pixels_to_body([[111.5, 111.5], [40, 120], [183, 120], [111.5, 200]])
        self.assertTrue(valid.all())
        np.testing.assert_allclose(xy[0], [FORWARD + HEIGHT * C / S, LEFT], atol=1e-10)
        self.assertAlmostEqual(xy[1, 0], xy[2, 0])
        self.assertAlmostEqual(xy[1, 1] + xy[2, 1], 2 * LEFT)
        self.assertGreater(xy[1, 1], 0)
        self.assertLess(xy[2, 1], 0)
        self.assertLess(xy[3, 0], xy[0, 0])

    def test_invalid_input_and_far_corners(self):
        xy, valid = pixels_to_body([[np.nan, 0], [100, np.inf], [-1, 100], [224, 120],
                                    [120, -1], [120, 224], [0, 0], [223, 0], [223, 223]])
        self.assertEqual(valid.tolist(), [False] * 8 + [True])
        self.assertTrue(np.isnan(xy[:-1]).all())
        empty, mask = pixels_to_body(np.empty((0, 2)))
        self.assertEqual((empty.shape, mask.shape), ((0, 2), (0,)))
        with self.assertRaises(ValueError):
            pixels_to_body([100, 100])

    def test_level_camera_rejects_upward_and_parallel_rays(self):
        with patch.multiple(_projection, _SIN=0.0, _COS=1.0), np.errstate(all="raise"):
            xy, valid = pixels_to_body([[111.5, 0], [111.5, 111.5], [111.5, 223]])
        self.assertEqual(valid.tolist(), [False, False, True])
        self.assertTrue(np.isnan(xy[:2]).all())


class MotionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        noise = np.random.default_rng(7).integers(0, 256, (800, 800), dtype=np.uint8)
        cls.texture = cv2.GaussianBlur(noise, (5, 5), 1)
        cls.x, cls.y = reference_floor()
        cls.first = cls.view(0, 0, 0)

    @classmethod
    def view(cls, dx, dy, yaw):
        # Sample a fixed plane from the new pose. No estimated motion is fed back.
        s, c = np.sin(yaw), np.cos(yaw)
        u = 400 - 1200 * (dy + s * cls.x + c * cls.y)
        v = 640 - 1200 * (dx + c * cls.x - s * cls.y)
        image = cv2.remap(cls.texture, u.astype(np.float32), v.astype(np.float32),
                          cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    def check_result(self, result, expected=None):
        self.assertEqual(set(result), {"dx_W", "dy_W", "dyaw_rad", "residual_px",
                                       "inliers", "valid", "reason"})
        json.dumps(result, allow_nan=False)
        pose = [result["dx_W"], result["dy_W"], result["dyaw_rad"]]
        if expected is None:
            self.assertIs(result["valid"], False)
            self.assertEqual(pose, [None] * 3)
            self.assertTrue(result["reason"] and result["reason"] != "ok")
        else:
            self.assertIs(result["valid"], True, result)
            self.assertGreaterEqual(result["inliers"], 8)
            self.assertLess(result["residual_px"], 0.5)
            np.testing.assert_allclose(pose[:2], expected[:2], atol=0.0003)
            self.assertAlmostEqual(pose[2], expected[2], delta=0.002)

    def test_signed_motion(self):
        for pose in [(0.004, 0, 0), (-0.004, 0, 0), (0, 0.003, 0), (0, -0.003, 0),
                     (0, 0, 0.024), (0, 0, -0.024), (0.004, -0.002, 0.02)]:
            with self.subTest(pose=pose):
                self.check_result(estimate_pair(self.first, self.view(*pose), 0.05), pose)

    def test_stationary_and_interval_limits(self):
        for dt in (0.020, 0.05, 0.160):
            self.check_result(estimate_pair(self.first, self.first.copy(), dt), (0, 0, 0))
        for dt in (-0.05, 0, 0.019, 0.161, 1.0, np.nan, np.inf, None):
            result = estimate_pair(self.first, self.first, dt)
            self.check_result(result)
            self.assertEqual(result["reason"], "invalid_dt")

    def test_missing_malformed_and_textureless(self):
        blank = np.zeros_like(self.first)
        for image in (None, self.first[0], self.first.astype(float), blank):
            self.check_result(estimate_pair(image, self.first, 0.05))
            self.check_result(estimate_pair(self.first, image, 0.05))
        self.check_result(estimate_pair(blank, blank, 0.05))

    def test_round_trip_error_discards_tracks(self):
        points = np.array([[u, v] for u in (30, 80, 130, 180) for v in (110, 180)],
                          np.float32).reshape(-1, 1, 2)
        ok = np.ones((8, 1), np.uint8)
        steps = [(points, ok, None), (points + 1, ok, None)]
        with patch.object(cv2, "goodFeaturesToTrack", return_value=points), \
                patch.object(cv2, "calcOpticalFlowPyrLK", side_effect=steps):
            result = estimate_pair(self.first, self.first, 0.05)
        self.check_result(result)
        self.assertEqual(result["reason"], "backward_lk")

    def test_final_support_and_residual(self):
        grid = np.array([[u, v] for u in range(40, 200, 30) for v in range(100, 200, 30)])
        for points in (grid * 0.05 + 110, np.column_stack((np.arange(90, 190),) * 2)):
            result = _motion._fit(points, points)
            self.check_result(result)
            self.assertEqual(result["reason"], "poor_spread")
        # Coherent zoom violates a rigid floor motion.
        zoom = _motion._fit(grid, (grid - 120) * 1.10 + 120)
        self.check_result(zoom)
        self.assertEqual(zoom["reason"], "high_residual")

    def test_repeated_refit_with_outliers(self):
        grid = np.array([[u, v] for u in range(40, 200, 15) for v in range(100, 200, 12)])
        end = grid + np.random.default_rng(1).normal(0, 0.4, grid.shape)
        end[:20] += [4, -3]
        result = _motion._fit(grid, end)
        self.check_result(result, (0, 0, 0))
        self.assertLessEqual(result["inliers"], len(grid) - 20)


class CoverageTests(unittest.TestCase):
    def test_consecutive_gaps_on_capture_clock(self):
        # Two short failures at the start, a success, then one longer interval.
        stamps = [0, 0.05, 0.10, 0.15, 0.75]
        rows = [dict(from_frame=i, to_frame=i+1, from_s=a, to_s=b, valid=i == 2,
                     reason="ok" if i == 2 else "invalid", elapsed_ms=1)
                for i, (a, b) in enumerate(zip(stamps, stamps[1:]))]
        summary = _summarize(rows)
        self.assertEqual(summary["acceptance"], 0.25)
        self.assertEqual(summary["gap_count"], 2)
        self.assertEqual(summary["longest_gap_pairs"], 2)
        self.assertAlmostEqual(summary["rejected_s"], 0.70)
        self.assertEqual(summary["long_gaps"], [summary["longest_gap"]])
        self.assertEqual(summary["longest_gap"]["from_frame"], 3)
        self.assertAlmostEqual(summary["longest_gap"]["duration_s"], 0.60)
        self.assertIsNone(_summarize(rows[2:3])["longest_gap"])
