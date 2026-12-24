"""Synthetic collision-lab regression checks, independent of Blender and CUDA."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cycles_runtime import Cycles, select
from geometry import collides, initial_pose_clear, load_config, sample_frame, sample_layout
from drive_obstacles import candidate, reference_sweep
from line_assist import observe
from sim_core import choose_sim
from jetank_ml.common import contract
from jetank_ml.controller import MotionSupervisor
from jetank_ml.motion import candidates


def preferences(*types):
    devices = [SimpleNamespace(name=t, type=t, use=True) for t in types]
    return SimpleNamespace(devices=devices, refresh_devices=lambda: None)


class DeviceTests(unittest.TestCase):
    def test_auto(self):
        for types, target in [(("CPU",), "CPU"), (("CPU","CUDA"), "CUDA"),
                              (("CPU","CUDA","OPTIX"), "OPTIX")]:
            prefs = preferences(*types)
            self.assertEqual(select(prefs, "AUTO")[0], target)
            self.assertEqual([d.type for d in prefs.devices if d.use], [target])
        with self.assertRaises(RuntimeError):
            select(preferences("CPU"), "OPTIX")
        self.assertEqual(select(preferences("CUDA"), "CPU")[0], "CPU")

    def test_device_error_only(self):
        prefs = preferences("CPU","CUDA","OPTIX")
        fake = SimpleNamespace(context=SimpleNamespace(preferences=SimpleNamespace(
            addons={"cycles":SimpleNamespace(preferences=prefs)})))
        scene = SimpleNamespace(render=SimpleNamespace(), cycles=SimpleNamespace(denoising_use_gpu=False))
        runtime = Cycles()
        with patch.dict(sys.modules, bpy=fake):
            runtime.configure("AUTO")
            runtime.apply(scene)
            self.assertTrue(scene.cycles.denoising_use_gpu)
            with self.assertRaisesRegex(RuntimeError, "bad path"):
                runtime.render(scene, Mock(side_effect=RuntimeError("bad path")))
            runtime.render(scene, Mock(side_effect=[RuntimeError("OptiX device error"),
                                                     RuntimeError("CUDA out of memory"), {"FINISHED"}]))
            self.assertEqual(runtime.info["failed"], ["OPTIX", "CUDA"])
            self.assertEqual(scene.cycles.device, "CPU")
            self.assertFalse(scene.render.use_persistent_data)
            self.assertFalse(scene.cycles.denoising_use_gpu)


class TapeTests(unittest.TestCase):
    def setUp(self):
        self.spec = contract(ROOT.parent/"mobilenetv2_tools/configs/contract_motion_v6.json")
        self.motions = candidates(self.spec, [0., 0.])
        self.drive = load_config()["drive"]
        self.logits = np.array([[[12., -12., -12.]] * len(self.motions)])

    def command(self, x, width=16):
        rgb = np.full((224,224,3), 190, np.uint8)
        if x is not None:
            rgb[:,x-width//2:x+width//2] = 55
        out = observe(rgb, self.spec["waypoint_rows_px"], self.logits)
        self.assertIs(out[0], self.logits)
        return choose_sim(out, self.spec, self.drive, motions=self.motions,
                          supervisor=MotionSupervisor(self.spec), line_assist=True)

    def test_steering_and_loss(self):
        self.assertGreater(self.command(60)["yaw_rate_rps"], 0)
        self.assertLess(self.command(164)["yaw_rate_rps"], 0)
        self.assertGreater(self.command(112)["speed_mps"], 0)
        self.assertEqual(self.command(None)["action"], "stop")
        self.assertEqual(self.command(112, 80)["action"], "stop")

    def test_cannot_steer_into_blocked_or_unknown(self):
        for unsafe in ([-12.,12.,-12.], [-12.,-12.,12.]):
            self.logits[0,self.motions[:,1] > 0] = unsafe
            self.assertEqual(self.command(60)["action"], "stop")


class PlacementTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config()
        self.config["track"]["routes"] = ["outer"]

    def trial(self, scenario, mode, seconds, seed):
        layout = sample_layout(self.config, seed)
        for i in range(384):
            frame = candidate(self.config, layout, scenario, seed+100000+i*104729, mode, seconds, .08)
            if frame:
                return frame
        self.fail((scenario, mode, seconds, seed))

    def test_block_or_pass_in_both_directions(self):
        for scenario in ("on_track", "reverse"):
            for mode in ("block", "side"):
                for seed in (0, 90, 376231):
                    with self.subTest(scenario=scenario, mode=mode, seed=seed):
                        frame = self.trial(scenario, mode, 3, seed)
                        trial = frame["placement"]
                        objects = frame["objects"]
                        self.assertEqual(len(objects), 1)
                        self.assertTrue(initial_pose_clear(frame["pose"], objects, self.config))
                        self.assertGreater(trial["forward_m"], self.config["camera"]["forward_offset_m"])
                        _, samples = reference_sweep(frame)
                        robot = self.config["robot"]
                        if mode == "block":
                            self.assertLessEqual(trial["nominal_contact_m"], trial["nominal_travel_m"])
                            self.assertTrue(any(collides(p, objects, robot) for _,p in samples(trial["nominal_travel_m"])))
                        else:
                            self.assertIsNone(trial["nominal_contact_m"])
                            self.assertFalse(any(collides(p, objects, robot, robot["clearance_margin_m"])
                                                 for _,p in samples(trial["sweep_m"])))

    def test_horizon_and_independent_sampling(self):
        layout = sample_layout(self.config, 90)
        before = sample_frame(self.config, layout, "obstacle", 100090)
        first = self.trial("on_track", "block", 3, 90)
        self.assertEqual(first, self.trial("on_track", "block", 3, 90))
        self.assertLess(self.trial("on_track", "block", 1, 90)["placement"]["along_m"],
                        first["placement"]["along_m"])
        self.assertEqual(before, sample_frame(self.config, layout, "obstacle", 100090))
        self.assertEqual(self.config["randomization"]["obstacle_count"], [2,5])
        with self.assertRaises(ValueError):
            self.trial("lost", "block", 3, 90)
