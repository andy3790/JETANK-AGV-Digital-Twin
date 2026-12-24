"""PC regression tests for the Nano trial, with no hardware or model access."""
from threading import Event
import unittest
from unittest.mock import Mock, patch

from agv_system.control import Fault
from agv_system.edge import FrameFeed
from . import compat
from .bundle import compatible, MODULES, ROOT
from .runtime import CameraPump, Trial, camera_ok, pull_sample


class RuntimeTest(unittest.TestCase):
    def test_packaged_modules_parse_as_python36(self):
        for package, names in MODULES.items():
            for name in names:
                source = (ROOT / package / (name + ".py")).read_text(encoding="utf8")
                with self.subTest(package=package, name=name):
                    compatible(source, package + "/" + name)

    def test_ms_not_rounded_back_by_ns_conversion(self):
        t = 138758.406
        with patch.object(compat, "monotonic", return_value=t):
            self.assertEqual(compat.monotonic_ns() // 1_000_000, int(t * 1000))

    def test_nonblocking_gstreamer_poll(self):
        sink = Mock()
        sink.emit.side_effect = [None, None, "sample"]
        with patch("agv_system.jetson.runtime.sleep") as wait:
            self.assertEqual(pull_sample(sink), "sample")
        self.assertEqual(wait.call_count, 2)
        for c in sink.emit.call_args_list:
            self.assertEqual(c.args, ("try-pull-sample", 0))

    def test_timeout_and_camera_failure(self):
        sink = Mock()
        sink.emit.return_value = None
        with patch("agv_system.jetson.runtime.monotonic", side_effect=[1, 1.1, 3]):
            self.assertIsNone(pull_sample(sink))
        camera = Mock()
        camera.read.side_effect = RuntimeError("capture timeout")
        feed = FrameFeed()
        pump = CameraPump(camera, feed, "boot")
        pump.run()
        self.assertEqual(feed._take(), Fault("CAMERA_ERROR"))
        camera.close.assert_called_once()

    def test_start_waits_for_mode_completion_and_frame(self):
        trial = Trial("boot", 5, Event())
        trial.begin, trial.tick, trial.stage, trial.pending = 10, 7, 3, "2"
        trial.status = Mock(state="STOPPING", state_rev=4)
        def ops():
            return [e.payload["op"] for e in trial.receive() if e.topic == "cmd/control"]
        with patch("agv_system.jetson.runtime.monotonic", return_value=10.4):
            self.assertEqual(ops(), [])
            trial.status.state = "AUTO_READY"
            trial.views = 1
            self.assertEqual(ops(), [])
            trial.pending = None
            trial.views = 0
            self.assertEqual(ops(), [])
            trial.views = 1
            self.assertEqual(ops(), ["START_AUTO"])
            self.assertEqual(ops(), [])

    def test_video_only_or_missing_stop_never_pass(self):
        report = dict(inferred=1, accepted=2, jpeg=1, sent=1, workers_closed=True,
                      camera_error=None, video_error=None, violations=0, rejected=[],
                      final_pwm=(0, 0), stop_confirmed=True, states={"BLOCKED": 1},
                      no_line=True, line_acquired=False, mock_nonzero=0,
                      inhibits={"TRACK_NOT_ACQUIRED": 1})
        self.assertTrue(camera_ok(report))
        for key, value in (("inferred", 0), ("stop_confirmed", False), ("mock_nonzero", 1),
                           ("jpeg", 0), ("inhibits", {"INFERENCE_STALL": 1}),
                           ("rejected", ["BUSY"]), ("final_pwm", (0.1, 0))):
            self.assertFalse(camera_ok(dict(report, **{key: value})))
