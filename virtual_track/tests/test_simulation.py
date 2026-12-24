import copy
import json
import math
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sim_core import Episode, Recorder, choose_sim, validate_config
from geometry import load_config, sample_layout, sample_frame
from model_bridge import ModelBridge, default_model
from jetank_ml.common import contract
from jetank_ml.controller import choose


def multitask_model():
    """Keep the original four-head model regression independent of UI defaults."""
    candidates = sorted((ROOT.parent / "mobilenetv2_tools/runs").glob("*/export/jetank.onnx"))
    for path in reversed(candidates):
        meta = path.with_suffix(".json")
        if meta.is_file() and json.loads(meta.read_text(encoding="utf-8")).get("kind") in ("joint", "merged"):
            return str(path)
    return ""


def prediction(y=0.):
    return [np.array([[[12., -12., -12.]] * 3]),
            np.array([[[.18, y], [.27, y], [.36, y]]]),
            np.full((1, 3), 12.), np.full((1, 1), 12.)]


class SimulationTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config()
        self.spec = contract()
        self.frame = {"pose": {"x": 0., "y": 0., "yaw": 0.}, "layout": {
            "points": [[0., 0.], [2., 0.], [2., 2.], [0., 2.]], "route_id": "outer"}, "scenario": "on_track"}

    def test_image_only_policy_moves_and_hardware_still_requires_measurements(self):
        output = prediction()
        command = choose_sim(output, self.spec, self.config["drive"])
        self.assertEqual(command["action"], "straight")
        episode = Episode(self.frame, self.config, [], seconds=2.)
        while not episode.termination:
            episode.advance(command)
        self.assertGreater(episode.pose["x"], .2)
        self.assertAlmostEqual(episode.pose["y"], 0.)
        self.assertEqual(choose(output, self.spec, {}, .01)["reason"], "drive_calibration_required")
        self.assertEqual(choose(output, self.spec, {}, 1.)["reason"], "stale_frame")

    def test_unknown_road_absent_and_invalid_predictions_stop(self):
        for change in (lambda o: o[0].__setitem__((0, slice(None), 2), 25.),
                       lambda o: o[3].fill(-12.), lambda o: o[1].fill(float("nan"))):
            outputs = prediction()
            change(outputs)
            self.assertEqual(choose_sim(outputs, self.spec, self.config["drive"])["action"], "stop")

    def test_only_labelled_turn_is_selected(self):
        command = choose_sim(prediction(.20), self.spec, self.config["drive"])
        self.assertEqual(command["action"], "left")
        self.assertGreater(command["right_pwm"], command["left_pwm"])
        self.assertAlmostEqual(command["yaw_rate_rps"] / command["speed_mps"], math.radians(60) / .3)

    def test_wrong_shape_stops_before_drive(self):
        outputs = prediction()
        outputs[1] = np.zeros((1, 2, 2))
        command = choose_sim(outputs, self.spec, self.config["drive"])
        self.assertEqual(command["reason"], "invalid_output_shape")
        self.assertEqual(command["left_pwm"], 0.)

    def test_collision_interception_is_failure(self):
        obstacle = {"shape": "box", "x": .24, "y": 0., "length": .02, "width": .4}
        episode = Episode(self.frame, self.config, [obstacle], seconds=10., dt=.25)
        while not episode.termination:
            episode.advance(choose_sim(prediction(), self.spec, self.config["drive"]))
        self.assertEqual(episode.termination, "collision")
        self.assertTrue(episode.summary()["collision"])
        self.assertFalse(episode.summary()["success"])
        self.assertLess(episode.pose["x"], .1 + 1e-6)

    def test_stopping_does_not_pass_as_safe_completion(self):
        outputs = prediction()
        outputs[3].fill(-12.)
        episode = Episode(self.frame, self.config, [], seconds=10., stall_seconds=.4)
        while not episode.termination:
            episode.advance(choose_sim(outputs, self.spec, self.config["drive"]))
        result = episode.summary()
        self.assertEqual(result["termination"], "stalled")
        self.assertFalse(result["success"])
        self.assertEqual(result["completion_fraction"], 0.)

    def test_initial_departure_recovery_and_offroad_no_progress(self):
        frame = copy.deepcopy(self.frame)
        frame["pose"]["y"] = -.2
        frame["pose"]["yaw"] = math.pi / 2
        episode = Episode(frame, self.config, [], seconds=2.5)
        while not episode.termination:
            episode.advance(choose_sim(prediction(), self.spec, self.config["drive"]))
        result = episode.summary()
        self.assertTrue(result["started_off_track"])
        self.assertTrue(result["recovered"])
        self.assertGreater(result["off_track_seconds"], 0.)
        self.assertLess(result["net_progress_m"], .01)

    def test_closed_route_wrap_completes_only_after_full_lap(self):
        frame = copy.deepcopy(self.frame)
        n, radius = 800, .5
        frame["layout"]["points"] = [[radius * math.cos(i * 2 * math.pi / n), radius * math.sin(i * 2 * math.pi / n)] for i in range(n)]
        frame["pose"] = dict(x=radius, y=0., yaw=math.pi / 2)
        config = copy.deepcopy(self.config)
        config["drive"]["time_constant_s"] = 0.
        from drive_model import velocity_commands
        left, right = velocity_commands(.12, .12 / radius, config["drive"])
        command = dict(action="left", reason="test_fixture", left_pwm=left, right_pwm=right)
        episode = Episode(frame, config, [], seconds=30., dt=.25)
        while not episode.termination:
            episode.advance(command)
        self.assertEqual(episode.termination, "lap_complete")
        self.assertGreater(episode.time, 25.)
        self.assertTrue(episode.summary()["success"])

    def test_reproducible_dynamics_and_route_contract(self):
        a, b = [Episode(self.frame, self.config, [], seconds=.35) for _ in range(2)]
        command = choose_sim(prediction(), self.spec, self.config["drive"])
        for episode in (a, b):
            while not episode.termination:
                episode.advance(command)
        self.assertEqual(a.summary(), b.summary())
        self.assertAlmostEqual(a.time, .35)
        with self.assertRaisesRegex(ValueError, "route"):
            validate_config(self.config, self.spec, "left_branch")

    def test_pixel_evaluation_credits_either_traversal(self):
        from drive_model import velocity_commands
        for direction in (1, -1):
            for reversed_storage in (False, True):
                frame = copy.deepcopy(self.frame)
                n, radius = 300, .5
                points = [[radius * math.cos(i * 2 * math.pi / n), radius * math.sin(i * 2 * math.pi / n)] for i in range(n)]
                frame['layout']['points'] = points[::-1] if reversed_storage else points
                frame['pose'] = dict(x=radius, y=0., yaw=direction * math.pi / 2)
                config = copy.deepcopy(self.config)
                config['drive']['time_constant_s'] = 0.
                left, right = velocity_commands(.12, direction * .12 / radius, config['drive'])
                episode = Episode(frame, config, [], seconds=30., dt=.25, bidirectional=True)
                while not episode.termination:
                    episode.advance(dict(action='test', reason='diagnostic_circle', left_pwm=left, right_pwm=right))
                self.assertTrue(episode.summary()['success'])
                self.assertGreater(episode.summary()['route_coverage_fraction'], .99)
                self.assertEqual(episode.summary()['route_traversal_sign'], direction * (-1 if reversed_storage else 1))

    def small_loop_episode(self, stall_seconds, bidirectional=False):
        frame = copy.deepcopy(self.frame)
        # Only the top of this small circle approaches the bottom of a larger
        # route. Off-road return motion previously escaped the progress debit.
        frame["layout"]["points"] = [[.15, 0.], [-.15, 0.], [-.15, .3], [.15, .3]]
        frame["pose"] = dict(x=.06, y=-.04, yaw=math.pi / 2)
        config = copy.deepcopy(self.config)
        config["track"]["off_track_threshold_m"] = .015
        config["drive"].update(time_constant_s=0., max_track_speed_m_s=1.)
        from drive_model import velocity_commands
        left, right = velocity_commands(.12, 2., config["drive"])
        episode = Episode(frame, config, [], seconds=80., dt=.25, stall_seconds=stall_seconds, bidirectional=bidirectional)
        command = dict(action="left", reason="repeated_partial_arc_fixture", left_pwm=left, right_pwm=right)
        while not episode.termination:
            episode.advance(command)
        return episode

    def test_repeating_a_small_route_section_never_completes_a_lap(self):
        episode = self.small_loop_episode(1000.)
        self.assertGreater(episode.progress, episode.route_length)
        self.assertEqual(episode.termination, "time_limit")
        self.assertLess(episode.summary()["completion_fraction"], .2)
        self.assertFalse(episode.summary()["success"])

    def test_moving_in_circles_ends_as_no_route_progress(self):
        episode = self.small_loop_episode(8.)
        self.assertEqual(episode.termination, "no_route_progress")
        self.assertLess(episode.time, 15.)
        self.assertGreater(episode.distance, .5)

    def test_pixel_direction_does_not_credit_repeated_partial_laps(self):
        episode = self.small_loop_episode(1000., bidirectional=True)
        self.assertEqual(episode.termination, 'time_limit')
        self.assertFalse(episode.summary()['success'])
        self.assertLess(episode.summary()['completion_fraction'], .2)

    def test_report_retains_predictions_images_and_error(self):
        import tempfile
        with tempfile.TemporaryDirectory() as folder:
            episode = Episode(self.frame, self.config, [], seconds=.1)
            recorder = Recorder(Path(folder) / "episode", episode, {"model_hash": "test"}, {})
            outputs = prediction()
            row = episode.advance(choose_sim(outputs, self.spec, self.config["drive"]))
            recorder.append(row, outputs, "frames/000000.png")
            report = recorder.finish()
            self.assertEqual(report["status"], "complete")
            self.assertTrue((recorder.directory / "index.html").exists())
            saved = json.loads((recorder.directory / "trajectory.jsonl").read_text())
            self.assertEqual(saved["outputs"], [v.tolist() for v in outputs])


class ModelIntegrationTests(unittest.TestCase):
    @unittest.skipUnless(multitask_model(), "A locally exported multitask model is needed")
    def test_real_onnx_worker_matches_direct_inference_and_closes(self):
        from inference_worker import Predictor
        model = multitask_model()
        rgb = np.random.default_rng(83).integers(0, 256, (224, 224, 3), dtype=np.uint8)
        bridge = ModelBridge(model, sys.executable)
        try:
            ready = bridge.wait()
            self.assertIn(ready["metadata"]["kind"], ("joint", "merged"))
            bridge.submit(rgb)
            with self.assertRaises(RuntimeError):
                bridge.submit(rgb)
            result = bridge.wait()
            direct, _ = Predictor(model).predict(rgb)
            for actual, expected in zip(result["outputs"], direct):
                np.testing.assert_allclose(actual, expected, atol=1e-6)
        finally:
            bridge.close()
        self.assertIsNotNone(bridge.process.poll())

    def test_worker_failure_is_reported_and_reaped(self):
        bridge = ModelBridge(ROOT / "missing.onnx", sys.executable)
        try:
            with self.assertRaises(RuntimeError):
                bridge.wait()
        finally:
            bridge.close()
        self.assertIsNotNone(bridge.process.poll())

    @unittest.skipUnless(default_model(), "A locally exported model is needed")
    def test_mismatched_metadata_rejected(self):
        import tempfile
        import shutil
        from inference_worker import Predictor
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.onnx"
            source = Path(default_model())
            shutil.copyfile(source, path)
            meta = json.loads(source.with_suffix(".json").read_text(encoding="utf-8"))
            meta["onnx_sha256"] = "wrong"
            path.with_suffix(".json").write_text(json.dumps(meta), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                Predictor(path)


if __name__ == "__main__":
    unittest.main()
