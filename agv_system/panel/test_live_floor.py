import json
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from agv_system.phase12.floor import Floor, cv2, np
from .live_floor import Maps


class PassiveFloorTests(TestCase):
    def setUp(self):
        pic = np.random.default_rng(421).integers(0, 255, (224,224,3), dtype=np.uint8)
        self.jpeg = cv2.imencode(".jpg", pic)[1].tobytes()

    def test_stationary_no_motor_prior_even_if_nonzero_supplied(self):
        f = Floor(camera_only=True)
        for n in range(5):
            self.assertTrue(f.add(n, n*.1, n*.08, n*.05, self.jpeg))
        scene = f.scene()
        self.assertEqual(len(scene["path"]), 1)
        self.assertEqual(scene["frames"], 5)
        self.assertGreater(scene["coverage"], 0)
        self.assertFalse(f.add(4, .5, 1., 0., self.jpeg))
        self.assertTrue(f.add(6, 2., .4, 0., self.jpeg))
        self.assertEqual(f.lost, 1)
        self.assertTrue(f.camera_only)
        self.assertEqual(f.frames, 1)

    def test_signed_optical_displacement_and_turn(self):
        f = Floor(camera_only=True)
        f.add(1, 1., 0., 0., self.jpeg)
        with patch("agv_system.phase12.floor.registration.refine", return_value=None), \
             patch("agv_system.phase12.floor.relative", return_value=(0., .014, -.1)):
            f.add(2, 1.1, 0., 0., self.jpeg)
        self.assertLess(f.theta, 0.)
        self.assertGreater(f.pos[1], 600)
        self.assertEqual(f.flows, 1)

    def test_three_derived_snapshots_without_camera(self):
        f = Floor(camera_only=True)
        f.add(1, 1., 0., 0., self.jpeg)
        with TemporaryDirectory() as folder:
            maps = Maps(folder)
            for i in (1,2,3,1):
                maps.save(i, f.scene(), "cw")
                self.assertTrue(maps.read(i)["stale"])
                self.assertEqual(json.loads(maps.file(i).read_bytes())["camera"], "")
            self.assertEqual(len(list(maps.root.iterdir())), 3)
            with self.assertRaises(ValueError):
                maps.save(4, f.scene(), "cw")
