"""Verify a fresh, device-free fixture, including the real viewer/replay path."""
from http.client import HTTPConnection
import io
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from zipfile import ZipFile

from PIL import Image

from agv_system.phase12.pc import workspace
from virtual_track.reconstruction.replay import Session
from virtual_track.reconstruction.twin import Twin
from virtual_track.reconstruction.twin.source import recording
from .generate import COUNT, SOURCE, generate


class GeneratedInput(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name) / "합성 자료"
        cls.entries = generate(cls.root)

    def test_synthetic_is_explicit_offline_and_non_overwriting(self):
        self.assertEqual(len(self.entries), 2)
        self.assertEqual(json.loads((self.root / "index.json").read_bytes())["source"], SOURCE)
        with self.assertRaises(FileExistsError):
            generate(self.root)
        with self.assertRaises(ValueError):
            workspace(self.root, "127.0.0.1", port=0)
        scene = json.loads((self.root / "synthetic-scene.json").read_bytes())
        self.assertEqual(scene["source"], SOURCE)
        self.assertEqual(len(scene["after"]["zones"]), 6)
        self.assertEqual(len(scene["after"]["path"]), COUNT)

    def test_default_web_address_shows_the_synthetic_recording(self):
        with workspace(self.root, None, port=0) as http:
            self.assertEqual(http.server_address[0], "127.0.0.1")
            worker = Thread(target=http.serve_forever, kwargs={"poll_interval": .02}, daemon=True)
            worker.start()
            try:
                for path in ("/", "/recording"):
                    client = HTTPConnection(*http.server_address, timeout=4)
                    try:
                        client.request("GET", path)
                        response = client.getresponse()
                        self.assertEqual(response.status, 200)
                        html = response.read().decode()
                        self.assertIn("합성 예제 · 관측 지도", html)
                        self.assertIn('id="live" hidden', html)
                    finally:
                        client.close()
            finally:
                http.shutdown()
                worker.join(timeout=3)

    def test_manifest_camera_and_motor_alignment(self):
        for entry in self.entries:
            self.assertEqual(entry["source"], SOURCE)
            session = Session(entry["session_key"], root=self.root)
            rows = list(session.iter_motors())
            with ZipFile(self.root / entry["frame_archive"]) as archive:
                info = json.loads(archive.read("manifest.json"))
                self.assertEqual(len(info["frames"]), COUNT + 1)
                self.assertEqual(info["run_id"], entry["run_id"])
                self.assertEqual(len(archive.namelist()), COUNT + 2)
                last = -1.
                for i, (item, frame, motor) in enumerate(zip(info["frames"], session.iter_frames(), rows, strict=True)):
                    self.assertEqual(i, frame["frame_id"])
                    self.assertEqual(i, motor["frame_id"])
                    self.assertEqual(frame["missing_fields"], ())
                    self.assertTrue(frame["valid"], frame["reason"])
                    self.assertEqual(frame["image_name"], item["image"])
                    self.assertEqual(frame["capture_mono_s"], item["capture_mono_s"])
                    self.assertEqual(frame["capture_mono_s"], motor["mono_s"])
                    self.assertEqual(round(motor["mono_s"] * 1e9), item["camera_pts_ns"])
                    self.assertGreater(motor["mono_s"], last)
                    last = motor["mono_s"]
                    with Image.open(io.BytesIO(archive.read(item["image"]))) as im:
                        self.assertEqual(im.size, (224, 224))
                        self.assertFalse(im.info)
                        self.assertFalse(im.getexif())
                self.assertEqual(rows[-1]["action"], "stop_returned")
                self.assertEqual((rows[-1]["left_pwm"], rows[-1]["right_pwm"]), (0., 0.))

    def test_both_recordings_map_without_control(self):
        for entry in self.entries:
            twin = Twin()
            generation = twin.switch("replay")
            colors = set()
            trajectory = []
            for n, (_, packet) in enumerate(recording(self.root, entry["session_key"])):
                colors.add(packet["recorded"]["landmark"])
                self.assertTrue(twin.receive(generation, n, **packet), (n, twin.status))
                trajectory.append(twin.robot)
            self.assertEqual(len(trajectory), COUNT + 1)
            self.assertEqual(colors - {None}, {"yellow", "orange", "red", "green", "purple", "blue"})
            self.assertGreater(math.dist(trajectory[0][:2], trajectory[COUNT//2][:2]), 50)
            self.assertLess(math.dist(trajectory[0][:2], trajectory[-1][:2]), 15)
            status = twin.snapshot()
            self.assertEqual(status["gaps"], 0)
            self.assertFalse(status["bridge"] or status["enabled"])
