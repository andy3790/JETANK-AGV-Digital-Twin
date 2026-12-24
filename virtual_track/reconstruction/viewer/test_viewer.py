"""Headless map, seek and loopback UI checks."""

import json
import threading
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import cv2
import numpy as np

from . import ReplayController, Viewer
from ._sources import demo_controller
from ._viewer import MAP_SIZE
from ._web import make_server


GROUND_LAYERS = ("observed", "texture", "centerline", "marker_candidates")
LAYERS = (*GROUND_LAYERS, "trajectory")


def _sample(index=0, *, x=0.0, y=0.0, yaw=0.0, **overrides):
    image = np.full((224, 224, 3), (160, 175, 190), np.uint8)
    image[:, 100:118] = (18, 20, 22)
    image[120:137, 143:161] = (245, 110, 40)
    frame = dict(session_key="test", frame_id=index, capture_mono_s=index / 20,
                 bgr=image, path_px=[[111, 200], [111, 170], [111, 140], [111, 110]],
                 landmark="blue", valid=True)
    pose = dict(session_key="test", frame_id=index, capture_mono_s=index / 20,
                x_W=x, y_W=y, yaw_rad=yaw, confidence=.7, valid=True, source="mock")
    pose.update(overrides)
    return frame, pose


class ViewerTest(unittest.TestCase):
    def assert_heading(self, viewer, point, direction):
        with (
            patch.object(cv2, "arrowedLine", wraps=cv2.arrowedLine) as arrow,
            patch.object(cv2, "circle", wraps=cv2.circle) as circle,
        ):
            screen = viewer.render()
        arrow.assert_called_once()
        circle.assert_called_once()
        self.assertEqual(circle.call_args.args[1], point)
        _, start, tip = arrow.call_args.args[:3]
        self.assertTrue(all(0 <= axis < MAP_SIZE for axis in (*start, *tip)))
        vector = np.subtract(tip, start)
        length = np.linalg.norm(vector)
        self.assertGreaterEqual(length, 11)
        heading = vector / length
        self.assertGreater(np.dot(heading, direction) / np.linalg.norm(direction), .995)

        with patch.object(cv2, "arrowedLine"):
            without_arrow = viewer.render()
        changed = np.any(screen != without_arrow, axis=2)
        rows, cols = np.nonzero(changed[40:600, 16:576])
        self.assertGreater(len(rows), 20)
        self.assertEqual(len(rows), np.count_nonzero(changed))
        delta = np.column_stack((cols, rows)) - start
        ahead = delta @ heading
        side = np.abs(delta @ [-heading[1], heading[0]])
        self.assertTrue(np.any((ahead > length * .85) & (side < 2)))  # Tip pixels.
        self.assertTrue(np.any((ahead > length * .5) & (side > 2.25)))  # Head wing.

    def test_empty_then_camera_pixels_and_distinct_layers(self):
        viewer = Viewer()
        self.assertEqual(viewer.status["observed_pixels"], 0)
        self.assertFalse(any(getattr(viewer, layer).any() for layer in LAYERS))
        initial = viewer.render()
        frame, pose = _sample()
        screen = viewer.render_step(frame, pose)
        self.assertEqual(initial.shape, (638, 838, 3))
        self.assertEqual(screen.dtype, np.uint8)
        np.testing.assert_array_equal(screen[40:264, 598:822], frame["bgr"])
        self.assertGreater(viewer.status["observed_pixels"], 0)
        self.assertTrue(viewer.status["mock_pose"])
        self.assertTrue(all(getattr(viewer, layer).any() for layer in LAYERS))
        self.assertTrue(np.any(np.all(viewer.texture[viewer.observed] == [18, 20, 22], axis=1)))
        self.assertFalse(viewer.texture[~viewer.observed].any())
        self.assertFalse((viewer.centerline & ~viewer.observed).any())
        self.assertFalse(((viewer.marker_candidates > 0) & ~viewer.observed).any())
        viewer.reset()
        np.testing.assert_array_equal(viewer.render(), initial)

    def test_invalid_inputs_cannot_add_map_or_trajectory(self):
        for overrides in (
            {"valid": False}, {"confidence": -0.1}, {"x_W": np.nan},
            {"session_key": "different"}, {"frame_id": 4}, {"capture_mono_s": 3.0},
        ):
            with self.subTest(overrides=overrides):
                viewer = Viewer()
                frame, pose = _sample(**overrides)
                viewer.render_step(frame, pose)
                self.assertEqual(viewer.accumulated_frames, 0)
                self.assertEqual(viewer.status["observed_pixels"], 0)
                self.assertFalse(any(getattr(viewer, layer).any() for layer in LAYERS))
                self.assertFalse(viewer.current_view.any())
                self.assertTrue(viewer.status["pose_reason"])

    def test_invalid_pose_holds_all_layers_and_breaks_trajectory(self):
        viewer = Viewer()
        viewer.render_step(*_sample())
        baseline = {layer: getattr(viewer, layer).copy() for layer in LAYERS}
        frame, pose = _sample(1, x=.25, valid=False, reason="loc_lost")
        screen = viewer.render_step(frame, pose)
        self.assertEqual(viewer.status["pose_reason"], "loc_lost")
        self.assertFalse(viewer.current_view.any())
        self.assertEqual(viewer.accumulated_frames, 1)
        np.testing.assert_array_equal(screen[40:264, 598:822], frame["bgr"])
        for layer, expected in baseline.items():
            np.testing.assert_array_equal(getattr(viewer, layer), expected)
        viewer.render_step(*_sample(2, x=.5))
        self.assertEqual(viewer.accumulated_frames, 2)
        self.assertEqual(np.count_nonzero(viewer.trajectory), 2 * np.count_nonzero(baseline["trajectory"]))

    def test_missing_image_gap_and_clip(self):
        viewer = Viewer()
        viewer.render_step(*_sample())
        frame, pose = _sample(2, x=.35)
        frame.update(bgr=None, valid=False, reason="png_missing", missing_fields=("sample",))
        viewer.render_step(frame, pose)
        self.assertEqual(viewer.status["frame_reason"], "png_missing")
        self.assertEqual(viewer.status["missing_fields"], ["sample"])
        self.assertEqual(viewer.status["missing_before"], 1)
        self.assertEqual(viewer.accumulated_frames, 1)
        viewer.render_step(*_sample(3, x=1e300))
        self.assertEqual(viewer.status["map_reason"], "outside_map")
        self.assertFalse(viewer.current_view.any())

    def test_mock_trajectory_origin_remains_visible_without_current_pose(self):
        viewer = Viewer()
        viewer.render_step(*_sample())
        viewer.render_step(_sample(1)[0], None)
        self.assertEqual(viewer.status["pose_reason"], "pose_missing")
        self.assertFalse(viewer.status["mock_pose"])
        self.assertTrue(viewer.status["mock_trajectory"])
        viewer.reset()
        self.assertFalse(viewer.status.get("mock_trajectory"))

    def test_pose_rotation_and_translation_follow_1b_axes(self):
        viewer = Viewer()
        viewer.render_step(*_sample())
        row, col = np.nonzero(viewer.observed)
        self.assertLess(row.mean(), 279.5)
        viewer.reset()
        viewer.render_step(*_sample(yaw=np.pi / 2))
        turned_row, turned_col = np.nonzero(viewer.observed)
        self.assertAlmostEqual(turned_col.mean(), row.mean(), delta=1)
        self.assertAlmostEqual(turned_row.mean(), 559 - col.mean(), delta=1)
        viewer.reset()
        viewer.render_step(*_sample(x=.12, y=.12))
        shifted_row, shifted_col = np.nonzero(viewer.observed)
        self.assertAlmostEqual(shifted_row.mean(), row.mean() - 28, delta=1)
        self.assertAlmostEqual(shifted_col.mean(), col.mean() - 28, delta=1)

    def test_seek_equals_sequential_in_every_layer_and_composite(self):
        controller = demo_controller(2.4)
        self.addCleanup(controller.close)
        self.assertEqual(controller.viewer.status["observed_pixels"], 0)
        for _ in range(23):
            expected_screen = controller.step()
        self.assertEqual(controller.index, 22)
        expected = {name: getattr(controller.viewer, name).copy()
                    for name in (*LAYERS, "current_view")}
        status = controller.viewer.status.copy()
        controller.seek(37)
        self.assertTrue((controller.viewer.observed & ~expected["observed"]).any())
        np.testing.assert_array_equal(controller.seek(22), expected_screen)
        self.assertEqual(controller.viewer.status, status)
        for layer, before in expected.items():
            np.testing.assert_array_equal(getattr(controller.viewer, layer), before)
        controller.step(-1)
        self.assertEqual(controller.index, 21)
        np.testing.assert_array_equal(controller.step(), expected_screen)
        controller.seek(-1)
        self.assertEqual(controller.viewer.status["observed_pixels"], 0)

    def test_demo_boundary_keeps_robot_and_rewinds_identically(self):
        controller = demo_controller(1)
        self.addCleanup(controller.close)
        viewer = controller.viewer
        for _ in range(36):
            controller.step()
        ground = {name: getattr(viewer, name).copy() for name in GROUND_LAYERS}
        accumulated = viewer.accumulated_frames
        self.assertGreater(viewer.status["view_pixels"], 0)

        screens = {}
        trace_pixels = np.count_nonzero(viewer.trajectory)
        for index in range(36, 44):
            screen = controller.step()
            self.assertEqual(viewer.status["map_reason"], "outside_map")
            self.assertEqual(viewer.status["view_pixels"], 0)
            self.assertEqual(viewer.accumulated_frames, accumulated)
            for name, before in ground.items():
                np.testing.assert_array_equal(getattr(viewer, name), before)
            new_trace_pixels = np.count_nonzero(viewer.trajectory)
            self.assertGreater(new_trace_pixels, trace_pixels, f"frame {index}")
            self.assertTrue(viewer.status["robot_visible"])
            trace_pixels = new_trace_pixels
            if index >= 39:
                yaw = index * .044
                center = (MAP_SIZE - 1) / 2
                point = (round(center - MAP_SIZE * .38 * (1 - np.cos(yaw))),
                         round(center - MAP_SIZE * .38 * np.sin(yaw)))
                self.assert_heading(viewer, point, (-np.sin(yaw), -np.cos(yaw)))
                screens[index] = screen
            if index == 39:
                expected_status = viewer.status.copy()
                expected_layers = {name: getattr(viewer, name).copy()
                                   for name in (*LAYERS, "current_view")}

        controller.step()
        self.assertFalse(viewer.status["robot_visible"])
        self.assertEqual(np.count_nonzero(viewer.trajectory), trace_pixels)
        controller.seek(71)
        self.assertGreater(viewer.status["view_pixels"], 0)
        self.assertFalse(viewer.status["robot_visible"])
        self.assertEqual(np.count_nonzero(viewer.trajectory), trace_pixels)
        for index in reversed(screens):
            np.testing.assert_array_equal(controller.seek(index), screens[index])
        self.assertEqual(viewer.status, expected_status)
        for name, before in expected_layers.items():
            np.testing.assert_array_equal(getattr(viewer, name), before)

    def test_heading_renders_at_four_edges_corners_and_interior(self):
        viewer = Viewer(map_span_W=1)
        edge, middle = MAP_SIZE - 1, MAP_SIZE // 2
        for point, yaw, direction in (
            ((middle, 0), 0, (0, -1)),
            ((edge, middle), -np.pi / 2, (1, 0)),
            ((middle, edge), np.pi, (0, 1)),
            ((0, middle), np.pi / 2, (-1, 0)),
            ((0, 0), np.pi / 4, (-1, -1)),
            ((edge, 0), -np.pi / 4, (1, -1)),
            ((0, edge), 3 * np.pi / 4, (-1, 1)),
            ((edge, edge), -3 * np.pi / 4, (1, 1)),
            ((middle, middle), -np.pi / 4, (1, -1)),
        ):
            with self.subTest(point=point, yaw=yaw):
                viewer.reset()
                col, row = point
                x, y = ((edge / 2 - axis) / MAP_SIZE for axis in (row, col))
                viewer.render_step(*_sample(x=x, y=y, yaw=yaw))
                self.assertTrue(viewer.status["robot_visible"])
                trace = viewer.trajectory.copy()
                self.assertTrue(trace[row, col])
                self.assert_heading(viewer, point, direction)
                np.testing.assert_array_equal(viewer.trajectory, trace)

    def test_heading_is_hidden_when_body_is_outside_despite_visible_ground(self):
        viewer = Viewer(map_span_W=1)
        with patch.object(cv2, "arrowedLine", wraps=cv2.arrowedLine) as arrow:
            screen = viewer.render_step(*_sample(x=.55, yaw=np.pi))
        self.assertGreater(viewer.status["view_pixels"], 0)
        self.assertFalse(viewer.status["robot_visible"])
        arrow.assert_not_called()
        self.assertFalse(viewer.trajectory.any())
        np.testing.assert_array_equal(screen, viewer.render())

    def test_ground_leaves_and_returns_without_breaking_in_map_trajectory(self):
        viewer = Viewer(map_span_W=1)
        viewer.render_step(*_sample(x=.47, y=-.2, yaw=np.pi))
        self.assertGreater(viewer.status["view_pixels"], 0)
        viewer.render_step(*_sample(1, x=.47, yaw=0))
        self.assertEqual(viewer.status["view_pixels"], 0)
        self.assertTrue(viewer.status["robot_visible"])
        viewer.render_step(*_sample(2, x=.47, y=.2, yaw=np.pi))
        self.assertGreater(viewer.status["view_pixels"], 0)
        self.assertTrue(viewer.status["robot_visible"])
        self.assertEqual(viewer.accumulated_frames, 2)
        row = np.flatnonzero(viewer.trajectory[:, 280]).item()
        self.assertTrue(viewer.trajectory[row, 168:392].all())

    def test_trajectory_does_not_bridge_invalid_missing_or_outside_frames(self):
        for interruption in ("invalid_pose", "missing_image", "missing_id", "outside_body"):
            with self.subTest(interruption=interruption):
                viewer = Viewer(map_span_W=1)
                viewer.render_step(*_sample())
                start = viewer.trajectory.copy()
                frame, pose = _sample(1, x=.55, yaw=np.pi)
                if interruption == "invalid_pose":
                    pose.update(valid=False)
                elif interruption == "missing_image":
                    frame.update(bgr=None, valid=False)
                if interruption != "missing_id":
                    viewer.render_step(frame, pose)
                    self.assertFalse(viewer.status["robot_visible"])
                    np.testing.assert_array_equal(viewer.trajectory, start)
                    if interruption == "outside_body":
                        self.assertGreater(viewer.status["view_pixels"], 0)
                viewer.render_step(*_sample(2, x=.25))
                self.assertEqual(np.count_nonzero(viewer.trajectory), 2 * np.count_nonzero(start))

    def test_seek_does_not_prefetch_pixels_or_poses(self):
        decoded, poses = [], []

        def frames():
            for index in range(4):
                decoded.append(index)
                yield _sample(index)[0]

        def pose_for_frame(frame):
            index = frame["frame_id"]
            poses.append(index)
            return _sample(index)[1]

        controller = ReplayController(frames, pose_for_frame, [0, 0.05, 0.12, None])
        self.addCleanup(controller.close)
        controller.seek(-1)
        self.assertEqual(decoded, [])
        controller.seek(1)
        self.assertEqual(decoded, [0, 1])
        self.assertEqual(poses, decoded)
        self.assertAlmostEqual(controller.next_delay_s, .07)
        controller.seek(0)
        self.assertEqual(decoded, [0, 1, 0])
        self.assertEqual(poses, decoded)


class LoopbackTest(unittest.TestCase):
    def test_empty_forward_seek_rewind_and_ui_routes(self):
        controller = demo_controller(2.4)
        self.addCleanup(controller.close)
        with make_server(controller, mock=True) as server:
            runner = threading.Thread(target=server.serve_forever, daemon=True)
            runner.start()
            url = f"http://127.0.0.1:{server.server_port}"

            def read(route, index=None):
                target = url + route
                if index is not None:
                    target = Request(target, json.dumps({"index": index}).encode(),
                                     {"Content-Type": "application/json"})
                with urlopen(target, timeout=5) as response:
                    return response.read()

            try:
                self.assertIn('id="seek"', read("/").decode())
                self.assertIn("/api/seek", read("/viewer.js").decode())
                initial = json.loads(read("/api/state"))
                self.assertEqual(initial["status"]["observed_pixels"], 0)
                self.assertTrue(initial["mock_provider"])
                first = json.loads(read("/api/seek", 0))
                self.assertGreater(first["status"]["observed_pixels"], 0)
                later = json.loads(read("/api/seek", 11))
                self.assertEqual(later["status"]["pose_reason"], "mock_pose_gap")
                self.assertEqual(later["status"]["view_pixels"], 0)
                self.assertEqual(first, json.loads(read("/api/seek", 0)))
                self.assertEqual(initial, json.loads(read("/api/seek", -1)))
                with self.assertRaises(HTTPError) as rejected:
                    read("/api/seek", True)
                self.assertEqual(rejected.exception.code, 400)
                rejected.exception.close()
            finally:
                server.shutdown()
                runner.join(timeout=5)


if __name__ == "__main__":
    unittest.main()
