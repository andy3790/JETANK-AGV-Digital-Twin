"""7B loopback HTTP to the actual 7C synthetic Panel. Run in a separate interpreter."""
import json
import os
from pathlib import Path
import subprocess
import sys
from threading import Thread
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import cv2

from .server import server
from .test_twin import simulated_twin


@unittest.skipUnless(os.getenv("JETANK_7C"), "set JETANK_7C to the read-only 7C tree")
class Link(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not sys.dont_write_bytecode:
            raise RuntimeError("run with -B")
        tree = Path(os.environ["JETANK_7C"]).resolve(strict=True)
        sys.path.insert(0, str(tree))
        cls.addClassCleanup(sys.path.remove, str(tree))
        from agv_system import dispatch
        from agv_system.navigation import BlockEvent
        from agv_system.video.stream import FrameStamp, VideoFrame
        for name, module in sys.modules.copy().items():
            if name.startswith("agv_system.") and getattr(module, "__file__", None):
                if not Path(module.__file__).resolve().is_relative_to(tree):
                    raise RuntimeError("run 7C separately from archive tests")
        cls.dispatch, cls.BlockEvent = dispatch, BlockEvent
        cls.FrameStamp, cls.VideoFrame = FrameStamp, VideoFrame
        print("7C", dispatch.__file__)

    def setUp(self):
        self.ms = 0
        self.panel = self.dispatch.Panel(clock=lambda: self.ms)
        self.sim = self.dispatch.Simulation(self.panel, "boot")
        self.addCleanup(self.sim.close)
        self.key = self.panel.open_screen()
        self.panel.action(self.key, dict(op="FOCUS", focus=1, active=True))
        self.tick(10)
        for op, cycles in (("CLAIM",12), ("OPEN_RUN",14), ("SET_MODE",6)):
            self.local(op)
            self.tick(cycles)
        self.assertEqual(self.read()["state"]["state"],"AUTO_READY")

    def read(self):
        return self.panel.snapshot(self.key)

    def tick(self, count):
        # The local 7C operator owns echo. The PC viewer receives no operator keys.
        for _ in range(count):
            self.ms += 25
            run_id = self.sim.runner.status.run_id
            self.sim.pump(stats=dict(active_run_id=run_id, can_open_run=not run_id))
            self.sim.runner.wait_inference()
            self.panel.storage_status(self.panel.storage_context(),
                                      dict(reconciled=True,can_open_run=not run_id),
                                      opened=bool(run_id))
            v = self.read()
            if self.ms % 100 == 0 and v["owner"] and v["seen"]:
                self.panel.action(self.key,dict(op="ECHO",focus=1,seen=v["seen"]))

    def local(self, op):
        v = self.read()
        data = self.dispatch.destination_action("stop-B", focus=1, seen=v["seen"],
                                                  token=(v.get("dispatch") or {}).get("token"))
        if op == "SET_MODE":
            data["mode"] = "AUTO"
        return self.panel.action(self.key, dict(data, op=op))

    def feed(self):
        v = self.read()
        keys = ("transport","current","last_confirmed","zero_confirmed","destination_available")
        console = {k:v[k] for k in keys}
        console["state"] = {k:v["state"].get(k) for k in (
            "boot_id","connection_id","environment_id","map_version","run_id",
            "state_rev","drive_epoch","state","mission_id")}
        f = self.sim.scene.last
        stamp = self.FrameStamp(f.boot_id, f.frame_id, f.capture_ms)
        video = self.VideoFrame(stamp, cv2.imencode(".jpg", f.bgr)[1].tobytes())
        self.twin.receive(self.twin.generation,self.ms,console,video,
                          graph=self.sim.graph.snapshot(),agv_now_ms=self.sim.clock())

    def start_pc(self, three=None):
        self.twin = simulated_twin(self.panel.request_from_twin, clock=lambda: self.ms/1000)
        self.feed()
        http = server(self.twin, three=three)
        self.addCleanup(http.server_close)
        thread = Thread(target=http.serve_forever, kwargs={"poll_interval":.01})
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(http.shutdown)
        self.origin = f"http://127.0.0.1:{http.server_port}"
        self.preview = self.snapshot()
        self.assertTrue(self.preview["simulation"])
        self.assertEqual(self.preview["nav"]["source"],"synthetic")
        self.assertTrue(self.preview["enabled"])
        self.assertIn("stop-B",[s["stop"] for s in self.preview["nav"]["stops"]])

    def snapshot(self):
        with urlopen(self.origin+"/snapshot",timeout=3) as response:
            body = response.read()
        for k in (b"session_id",b"seen",b"token",b"owner"):
            self.assertNotIn(k,body)
        return json.loads(body)

    def send(self, stop="stop-B", ctx=None):
        body = dict(stop=stop,context=self.preview["context"] if ctx is None else ctx)
        req = Request(self.origin+"/request",json.dumps(body).encode(),
                      {"Origin":self.origin,"Content-Type":"application/json"})
        try:
            with urlopen(req,timeout=3) as response:
                return response.status
        except HTTPError as error:
            error.close()
            return error.code

    def stationary(self):
        self.assertFalse(self.sim.audit.missions)
        self.assertFalse(self.sim.audit.starts)
        self.assertEqual(self.sim.audit.nonzero,0)
        self.assertIsNone(self.read()["state"].get("mission_id"))
        self.assertFalse(any(self.sim.motor.pwm))

    def test_single_unapproved_proposal(self):
        # Observe the real return value of 7C without replacing its decision.
        proposals = []
        original = self.panel.request_destination

        def observe(run, stop):
            result = original(run,stop)
            proposals.append(result)
            return result

        with patch.object(self.panel,"request_destination",side_effect=observe):
            self.start_pc()
            self.assertIsNone(self.read()["suggestion"])
            self.assertFalse(proposals)
            self.assertEqual(self.send("unknown"),400)
            self.assertEqual(self.send(ctx=["old"]),400)
            self.assertEqual(self.send(),200)
            self.assertEqual(self.send(),400)
            self.assertEqual(self.send("unknown"),400)
            self.tick(10)
            self.assertEqual(proposals,[{"destination":"stop-B","approved":False}])
            self.assertEqual(self.read()["suggestion"],"stop-B")
            self.assertIsNone(self.sim.dispatch.route)
            self.assertFalse(self.sim.audit.approvals)
            self.stationary()

    def test_stale_map_and_context_at_rpi(self):
        self.start_pc()
        self.sim.graph.block(self.BlockEvent(self.sim.dispatch.run,"JB",1,True))
        self.assertEqual(self.send(),409)  # current at PC, rejected by RPi
        self.assertIsNone(self.read()["suggestion"])
        self.tick(2)
        self.feed()
        self.assertEqual(self.send("stop-K"),400)
        self.stationary()

    def test_rpi_rejects_former_connection_even_if_pc_is_behind(self):
        self.start_pc()
        self.sim.disconnect()
        self.sim.connect()
        # The PC missed both transitions and still holds a recent snapshot.
        self.tick(6)
        self.assertTrue(self.snapshot()["enabled"])
        self.assertEqual(self.send(),409)
        self.assertIsNone(self.read()["suggestion"])
        self.stationary()

    @unittest.skipUnless(os.getenv("JETANK_PANEL_OUT"), "fresh Chrome output path required")
    def test_browser_late_reply(self):
        out = Path(os.environ["JETANK_PANEL_OUT"])
        out.mkdir()
        self.start_pc(three=os.environ["JETANK_THREE"])
        self.assertIsNone(self.read()["suggestion"])
        with patch.object(self.panel, "request_destination",
                          wraps=self.panel.request_destination) as decisions:
            subprocess.run(["node",Path(__file__).with_name("test_panel.cjs"),
                            self.origin,out], check=True, timeout=40)
            decisions.assert_called_once_with(self.sim.dispatch.run,"stop-B")
        self.tick(10)
        self.assertEqual(self.read()["suggestion"],"stop-B")
        self.assertIsNone(self.sim.dispatch.route)
        self.assertFalse(self.sim.audit.approvals)
        self.stationary()

    def test_disconnect_reconnect(self):
        self.start_pc()
        with patch.object(self.panel,"request_destination",
                          wraps=self.panel.request_destination) as proposals:
            self.sim.disconnect()
            self.assertEqual(self.send(),409)
            self.tick(2)
            self.feed()
            self.assertFalse(self.snapshot()["online"])
            self.assertEqual(self.send("stop-K"),400)
            self.sim.connect()
            self.tick(10)
            self.local("CLAIM")
            self.tick(10)
            self.local("RESET")
            self.tick(6)
            self.local("SET_MODE")
            self.tick(6)
            self.feed()
            restored = self.snapshot()
            self.assertTrue(restored["enabled"])
            self.assertNotEqual(restored["context"],self.preview["context"])
            self.assertEqual(self.send(),400)
            self.assertIsNone(self.read()["suggestion"])
            proposals.assert_not_called()
            self.stationary()

    def test_rpi_only(self):
        self.assertFalse(self.local("DESTINATION")["preview"]["approved"])
        self.tick(10)
        self.stationary()
        self.local("APPROVE")
        self.tick(10)
        self.stationary()
        self.local("START")
        self.tick(115)
        self.assertEqual(self.sim.dispatch.phase,"ARRIVED")
        self.assertEqual(len(self.sim.audit.missions),1)
        self.assertGreater(self.sim.audit.nonzero,0)
        self.assertEqual(self.sim.audit.unapproved,0)
        self.assertFalse(any(self.sim.motor.pwm))
