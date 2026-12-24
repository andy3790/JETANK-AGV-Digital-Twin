"""No hardware, credentials, app server or network needed."""
import ast
from contextlib import redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from scripts import jetank
from agv_system.panel import stage
from agv_system.storage import firestore
from agv_system.storage.remote import RemoteError


class Configuration(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory(prefix="맵 설정 ")
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        env = patch.dict(os.environ, {}, clear=False)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("JETANK_FIELD_SESSION", None)

    def config(self, target, **values):
        data = jetank.read(jetank.CONFIGS / (target + ".example.json"))
        data.update(values)
        path = self.root / "settings.json"
        path.write_text(json.dumps(data), encoding="utf-8-sig")
        return jetank.load(path)

    def test_check_never_launches_services(self):
        with patch.object(jetank.subprocess, "call") as call, redirect_stdout(StringIO()):
            self.assertEqual(jetank.main([]), 0)
            for target in ("pc", "rpi", "jetson"):
                path = jetank.CONFIGS / (target + ".example.json")
                self.assertEqual(jetank.main(["check", "--config", str(path)]), 0)
            call.assert_not_called()

    def test_invalid_configuration_fails_closed(self):
        for target, values in (("pc", {"port": True}), ("pc", {"port": 65536}),
                               ("pc", {"motor": True}), ("rpi", {"agv_ip": "-x"}),
                               ("rpi", {"firebase": "false"}), ("rpi", {"firebase": True}),
                               ("jetson", {"container": "-e"}),
                               ("jetson", {"container_root": "../robot"})):
            with self.subTest(target=target, keys=list(values)), self.assertRaises(ValueError):
                self.config(target, **values)
        with self.assertRaises(ValueError):
            jetank.unique([("port", 1), ("port", 2)])

    def test_pc_paths_resolve_from_json_and_cannot_connect(self):
        os.environ.update(JETANK_FIRESTORE="1", JETANK_FIREBASE_KEY="old", JETANK_TWIN="1")
        data = self.config("pc", recordings="예제", preview_data="예제", port=18091)
        folder = self.root / "예제"
        folder.mkdir()
        for action, file in (("preview", "align22bcw-closure.json"), ("replay", "index.json")):
            with self.assertRaises(ValueError):
                jetank.launch(action, data)
            (folder / file).touch()
            cmd, cwd, env = jetank.launch(action, data)
            self.assertNotIn("--pi", cmd)
            self.assertNotIn("JETANK_FIREBASE_KEY", env)
            self.assertNotIn("JETANK_TWIN", env)
            self.assertEqual(cwd, jetank.ROOT)
            if action == "preview":
                self.assertEqual(env["JETANK_PREVIEW_DATA"], str(folder.resolve()))
            else:
                self.assertEqual(cmd[-4:], ["--root", str(folder.resolve()), "--port", "18091"])
        with self.assertRaises(ValueError):
            jetank.launch("edge", data)

    def test_rpi_options_are_explicit_and_child_only(self):
        os.environ.update(JETANK_FIRESTORE="1", LLAMA_MODEL_PATH="old")
        folder = self.root / "panel9b"
        folder.mkdir()
        (folder / "start_panel.sh").touch()
        options = dict(controller_root=".", python=sys.executable, store="db",
                       agv_ip="192.0.2.10", broker_port=21883, video_port=18080, panel_port=18074)
        cmd, cwd, env = jetank.launch("panel", self.config("rpi", **options))
        self.assertEqual(cmd[-1], options["agv_ip"])
        self.assertEqual(cwd, folder.resolve())
        self.assertEqual(env["JETANK_STORE"], str((self.root / "db").resolve()))
        self.assertEqual(env["JETANK_BROKER_PORT"], "21883")
        self.assertEqual(env["JETANK_VIDEO_PORT"], "18080")
        self.assertEqual(env["JETANK_PORT"], "18074")
        self.assertEqual(env["JETANK_FIRESTORE"], "0")
        self.assertNotIn("LLAMA_MODEL_PATH", env)
        options.update(firebase=True, firebase_key="test.json", qwen_gguf="mock.gguf")
        data = self.config("rpi", **options)
        with self.assertRaises(ValueError):
            jetank.launch("panel", data)
        for name in ("test.json", "mock.gguf"):
            (self.root / name).touch()
        cmd, _, env = jetank.launch("panel", data)
        self.assertEqual(env["JETANK_FIRESTORE"], "1")
        self.assertNotIn(data["firebase_key"], cmd)
        self.assertEqual(env["LLAMA_MODEL_PATH"], data["qwen_gguf"])
        self.assertEqual(os.environ["LLAMA_MODEL_PATH"], "old")

    def test_edge_launcher_only_selects_mock_motors(self):
        folder = self.root / "edge9b"
        folder.mkdir()
        (folder / "start_edge.sh").touch()
        data = self.config("jetson", agv_root=".", broker="192.0.2.3",
                           container_root="/mnt/robot lab", container="lab", broker_port=21883)
        cmd, _, env = jetank.launch("edge", data)
        self.assertEqual(cmd[1:], [str(folder.resolve() / "start_edge.sh"), "start", data["broker"]])
        self.assertEqual(env["JETANK_CONTAINER_ROOT"], "/mnt/robot lab")
        self.assertEqual(env["JETANK_BROKER_PORT"], "21883")
        os.environ["JETANK_FIELD_SESSION"] = "paired"
        with self.assertRaises(ValueError):
            jetank.launch("edge", data)

    def test_firebase_requires_explicit_key_and_uses_history_only(self):
        os.environ.pop("JETANK_FIREBASE_KEY", None)
        with self.assertRaises(RemoteError):
            firestore.connect()
        sdk = Mock()
        sdk.get_app.side_effect = ValueError()
        os.environ["JETANK_FIREBASE_KEY"] = "dummy-service-key.json"
        with patch.dict(sys.modules, firebase_admin=sdk):
            firestore.connect()
        sdk.credentials.Certificate.assert_called_once_with("dummy-service-key.json")
        sdk.firestore.client.return_value.collection.assert_called_once_with(firestore.COLLECTION)
        sdk.firestore.client.return_value.collection.return_value.document.assert_not_called()

    def test_device_staging_keeps_field_driver_separate(self):
        edge = self.root / "edge9b"
        panel = self.root / "panel9b"
        stage.edge_code(edge)
        self.assertFalse((edge / "agv_system/jetson/field_pad.py").exists())
        self.assertFalse((edge / "start_field.sh").exists())
        self.assertIn("--mock-pad", (edge / "start_edge.sh").read_text(encoding="utf8"))
        stage.field_overlay(edge)
        self.assertIn("--onsite-spotter", (edge / "start_field.sh").read_text(encoding="utf8"))
        for path in edge.rglob("*.py"):
            ast.parse(path.read_text(encoding="utf8"), filename=str(path), feature_version=(3, 6))
        stage.pi(panel)
        for path in ("panel/live.py", "panel_preview/paint.py", "phase12/lens.json",
                     "console/__main__.py", "storage/firestore.py"):
            self.assertTrue((panel / "agv_system" / path).is_file(), path)
        self.assertIn("JETANK_FIRESTORE:-0", (panel / "start_panel.sh").read_text(encoding="utf8"))
