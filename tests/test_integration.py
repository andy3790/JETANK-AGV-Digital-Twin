"""Local monorepo checks. No vehicle, broker, model or recording is required."""
import json
from http.client import HTTPConnection
from pathlib import Path
from threading import Thread
import unittest

import numpy as np

from agv_system.phase12.pc import workspace
from virtual_track import drive_model, field_drive
from virtual_track.reconstruction import _profile
from virtual_track.reconstruction.geometry import _projection
from virtual_track.reconstruction.pose import _drive
from virtual_track.reconstruction.slam_eval import _prepare


ROOT = Path(__file__).resolve().parents[1]


class IntegratedTree(unittest.TestCase):
    def test_projection_and_replay_use_the_fitted_camera(self):
        self.assertEqual(_profile.TRACK, ROOT / "virtual_track")
        self.assertNotEqual(_profile.CAMERA_CONFIG, _profile.TRACK / "config.json")
        self.assertEqual(_projection._CONFIG, _profile.CAMERA_CONFIG)
        self.assertEqual(_prepare.CONFIG, _profile.CAMERA_CONFIG)
        field = json.loads(_profile.CAMERA_CONFIG.read_bytes())
        self.assertEqual(field["camera"]["intrinsics_reference_size"], [224, 224])
        pixel = np.array([[112., 155.]])
        world, ok = _projection.pixels_to_body(pixel)
        self.assertTrue(ok.all())
        np.testing.assert_allclose(_projection._body_to_pixels(world), pixel, atol=1e-6)
        self.assertEqual(_drive._DRIVE, field_drive.configured_drive(field, "field"))

    def test_nominal_drive_retains_left_deadband_and_coasting(self):
        cfg = json.loads((_profile.TRACK / "config.json").read_bytes())
        nominal = dict(cfg["drive"], left_deadband=.48, right_deadband=.1,
                       coast_time_s=.2, time_constant_s=.05)
        self.assertNotIn("field", nominal)
        origin = dict(x=0., y=0., yaw=0.)
        _, (left, right) = drive_model.integrate(origin, (0., 0.), .4, .4, .2, nominal)
        self.assertEqual(left, 0.)
        self.assertGreater(right, 0.)
        _, coast = drive_model.integrate(origin, (.2, .2), 0., 0., .1, nominal)
        np.testing.assert_allclose(coast, [.2 * np.exp(-.5)] * 2)

    def test_local_pc_surfaces_can_share_one_server(self):
        with workspace(root=None, pi=None, port=0) as http:
            self.assertEqual(http.server_address[0], "127.0.0.1")
            thread = Thread(target=http.serve_forever, kwargs={"poll_interval": .05}, daemon=True)
            thread.start()
            try:
                def get(path):
                    client = HTTPConnection(*http.server_address, timeout=3)
                    try:
                        client.request("GET", path)
                        response = client.getresponse()
                        self.assertEqual(response.status, 200, path)
                        return response.read()
                    finally:
                        client.close()
                self.assertIn(b"/field.js", get("/"))
                self.assertIn("기록 재생 전용", get("/recording").decode())
                self.assertTrue(get("/scene.js"))
                self.assertIsNone(json.loads(get("/scene")))
                self.assertFalse(json.loads(get("/state"))["panel"])
            finally:
                http.shutdown()
                thread.join(3)
                self.assertFalse(thread.is_alive())

    def test_review_uses_the_integrated_packages(self):
        from agv_system.rehearsal import video
        from agv_system.phase12 import evaluate
        from virtual_track.reconstruction import twin
        for module in (twin, video, evaluate, _drive, _projection):
            self.assertTrue(Path(module.__file__).resolve().is_relative_to(ROOT))
