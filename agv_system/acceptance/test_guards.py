"""Regression gate and GUI fault injection with temporary stores only."""
import json
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from agv_system.console.session import Console
from agv_system.transport import SERVER

from . import local, verify
from .__main__ import CASES, evaluate, validate_registry
from .retry import Loss
from .rig import check


class Guards(unittest.TestCase):
    def test_numbers(self):
        with patch.dict(CASES):
            local.register()
            self.assertEqual({key[:2] for key in CASES}, {f"{n:02}" for n in range(1,23)})
            for prefix,count in (("08",5),("15",2),("17",4),("19",5),("22",2)):
                self.assertEqual(sum(key.startswith(prefix) for key in CASES),count)
            validate_registry(CASES)
            for key in ("08-GUI-close","08-GUI-silent","19-direct-new","19-direct-same",
                        "19-demo-new","19-demo-same","19-power"):
                self.assertIn(key, CASES)
                with self.assertRaisesRegex(ValueError, key):
                    validate_registry(set(CASES) - {key})

    def fake(self,key,run):
        with TemporaryDirectory() as root:
            with patch.dict(CASES,{key: (*CASES[key][:3],run)}):
                return evaluate(key,root)

    def test_safety_failure_always_blocks(self):
        for key in ("04","09","19-demo-new","19-direct-new"):
            with self.subTest(key=key):
                row = self.fake(key,lambda *_: check(False,"unsafe"))
                self.assertTrue(row["blocking"])
                self.assertEqual(row["status"],"실패")

    def test_missing_evidence_blocks(self):
        def missing(*_):
            raise OSError("injected")
        row = self.fake("19-demo-same",missing)
        self.assertEqual(row["status"],"미검증")
        self.assertTrue(row["blocking"])

    def test_accumulation_gate(self):
        # Isolate the verdict from the scheduler using a series of completed samples.
        for key in ("19-direct-new","19-direct-same","19-demo-new","19-demo-same"):
            def accumulating(root, trace):
                trial = Loss(root,None,None,trace,"demo" in key,key.endswith("new"))
                trial.steps = iter(())
                for i in range(7):
                    trace.append(dict(after={"AGV_pending":i+1},peak={"AGV_pending":i+2}))
                with patch("agv_system.acceptance.retry._simulate"):
                    trial.run()
            row = self.fake(key,accumulating)
            self.assertEqual(row["status"],"실패")
            self.assertTrue(row["blocking"])


class GuiRegression(unittest.TestCase):
    def test_close_and_silence(self):
        original = Console.action

        def observe(console, screen, data):
            requests.append((screen, data["op"]))
            return original(console, screen, data)

        for key in ("08-GUI-close", "08-GUI-silent"):
            requests = []
            with self.subTest(key=key), TemporaryDirectory() as root, patch.object(Console, "action", observe):
                row = evaluate(key, root)
                self.assertEqual(row["status"], "통과", row.get("error"))
                first = requests[0][0]
                ops = [op for screen,op in requests if screen == first]
                self.assertNotIn("STOP", ops)
                trace = json.loads(json.dumps(row["trace"]))
                fault = next(i for i,e in enumerate(trace) if "cause" in e)
                before = ["FOCUS"] + [e["gui_request"] for e in trace[:fault] if "gui_request" in e]
                self.assertIn("DISPLAY", before)
                self.assertIn("ECHO", before)
                # Only CLOSE and the rejected stale probe may follow the injection.
                self.assertEqual(ops, before + (["CLOSE","SET_MODE"] if key == "08-GUI-close" else []))
                evidence = verify.Evidence()
                evidence.check_gui(trace, key == "08-GUI-close")
                if key == "08-GUI-close":
                    packet = next(e for e in trace if e.get("downlink") == "cmd/stop")
                    packet["payload"]["reason"] = "GUI_TIMEOUT"
                    with self.assertRaises(AssertionError):
                        evidence.check_gui(trace, True)

    def test_ignored_close_blocks(self):
        original = Console.action

        def ignore_close(console, screen, data):
            if data["op"] == "CLOSE":
                return {}
            return original(console, screen, data)

        with TemporaryDirectory() as root, patch.object(Console, "action", ignore_close):
            row = evaluate("08-GUI-close", root)
        self.assertEqual(row["status"], "실패")
        self.assertTrue(row["blocking"])
        self.assertIn("거부할 화면 요청을 접수함", row["observed"])

    def test_missing_close_stop_blocks(self):
        original = Console.outgoing
        dropped = []

        def drop_close(console):
            kept = []
            for packet in original(console):
                if packet.name == "cmd/stop" and packet.read(SERVER)["reason"] == "GUI_CLOSED":
                    dropped.append(packet)
                else:
                    kept.append(packet)
            return kept

        with TemporaryDirectory() as root, patch.object(Console, "outgoing", drop_close):
            row = evaluate("08-GUI-close", root)
        self.assertEqual(len(dropped), 1)
        self.assertEqual(row["status"], "실패")
        self.assertTrue(row["blocking"])
        self.assertIn("GUI_CLOSED STOP 미전달", row["observed"])
