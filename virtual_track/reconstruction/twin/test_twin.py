"""Synthetic contracts and optional H comparison. No devices."""
import os
from itertools import islice
from threading import Thread
from unittest import TestCase, skipUnless
from unittest.mock import patch
from urllib.request import Request, urlopen
from urllib.error import HTTPError

import cv2
import numpy as np

from ..pose import estimate_poses
from ..replay import Session
from . import Twin, recording
from .source import paced
from .server import server


def sample(i=1, boot="b", run="r", link="c"):
    stamp = dict(boot_id=boot, frame_id=i, capture_ms=50*i)
    state = dict(boot_id=boot, run_id=run, connection_id=link, environment_id="E",
                 map_version="V", state_rev=5, drive_epoch=2, state="STANDBY")
    console = dict(current=True, transport=True, last_confirmed="UTC-1", state=state,
                   zero_confirmed=True, destination_available=True)
    image = np.random.default_rng(1).integers(130, 250, (224, 224, 3), dtype=np.uint8)
    image[:, 106:115] = 0
    video = dict(stamp=stamp, jpeg=cv2.imencode(".jpg", image)[1].tobytes())
    area = dict(component_id=1, stable=True, outline_px=[[65,155],[95,155],[95,180],[65,180]])
    obs = dict(stamp, areas=[area], stops=[])
    return dict(console=console, video=video, agv_now_ms=50*i, observation=obs)


def simulated_twin(destination, **kwargs):
    """Only in isolated tests. Never enable an observed source on this instance."""
    twin = Twin(destination=destination, **kwargs)
    twin._request_source = "synthetic"
    return twin


def network(packet):
    graph = dict(schema="navigation/view/1", revision=1, environment_id="E", map_version="V",
                 source="synthetic", nodes=[], segments=[], visits=[])
    for node,x in zip("AB", [0,.2]):
        graph["nodes"].append(dict(node_id=node, stop_id="stop-"+node, area_id="area-"+node,
                                   matched=True, kind="stop", xy_W=[x,0], registration_ref="test"))
    edge = dict(segment_id="AB", start="A", end="B", direction="forward", blocked=False,
                verified=True, available=True, ambiguous=False)
    graph["segments"].append(edge)
    packet.update(graph=graph, registration=dict(packet["console"]["state"],ref="test"))


class Checks(TestCase):
    def setUp(self):
        self.now = 5
        self.log = []
        self.t = simulated_twin(self.log.append, clock=lambda: self.now)
        self.g = self.t.generation

    def feed(self, serial, packet):
        return self.t.receive(self.g, serial, **packet)

    def test_empty_texture_and_keys(self):
        self.assertEqual(self.t.snapshot()["info"]["observed_pixels"], 0)
        p = sample()
        self.assertTrue(self.feed(1, p))
        s = self.t.snapshot()
        self.assertTrue(s["layers"]["areas"] and s["layers"]["ink"] and s["layers"]["fov"])
        self.assertTrue(np.all(self.t.viewer.texture[~self.t.viewer.observed] == 0))
        for k in ("boot_id","frame_id","capture_ms"):
            p = sample()
            p["observation"][k] = "wrong"
            t = Twin()
            t.receive(t.generation, 1, **p)
            self.assertFalse(t.zones)
        self.assertFalse(self.feed(2, sample(2, boot="foreign") | {"console":p["console"]}))
        self.assertEqual(self.t.viewer.accumulated_frames, 1)

    def test_gap_stale_and_reconnect(self):
        self.feed(1, sample())
        self.now += .31
        self.assertEqual(self.t.snapshot()["status"], "video_timeout")
        self.now += .2
        self.assertFalse(self.t.snapshot()["online"])
        self.assertEqual(self.t.snapshot()["confirmed"], "UTC-1")
        self.assertFalse(self.feed(2, sample(2) | dict(agv_now_ms=400)))
        self.assertFalse(self.feed(3, sample(3) | dict(received_at=5)))
        self.feed(4, sample(4))
        self.assertEqual(self.t.gaps, 2)
        self.assertIsNone(self.t.snapshot()["robot"])
        self.assertFalse(self.feed(5, sample(3)))
        self.assertFalse(self.feed(6, dict(console=dict(current=False))))
        self.assertTrue(self.feed(7, sample(9, link="new")))
        self.assertFalse(self.feed(8, sample(10)))
        self.assertTrue(self.feed(9, sample(11, run="next", link="new")))
        self.assertFalse(self.feed(10, sample(12, link="new")))
        self.assertEqual(self.t.viewer.accumulated_frames, 1)
        self.assertFalse(self.feed(8, sample(1, run="other")))
        self.assertEqual(self.t.scope[-1], "next")
        self.assertFalse(self.log)

    def test_confidence_and_missing(self):
        self.feed(1,sample())
        before = self.t.viewer.observed.copy()
        with patch.object(self.t, "estimator", iter([dict(valid=True,confidence=.1,
                  x_W=.2,y_W=0,yaw_rad=0,session_key="r",frame_id=2)])):
            self.assertFalse(self.feed(2,sample(2)))
        s = self.t.snapshot()
        self.assertEqual(s["status"],"low_confidence")
        self.assertIsNone(s["robot"])
        np.testing.assert_array_equal(before,self.t.viewer.observed)
        self.feed(3,dict(console=sample()["console"]))
        self.assertEqual(self.t.snapshot()["status"], "missing_frame")

    def test_closed_run_and_late_connection(self):
        p = sample()
        network(p)
        self.feed(1,p)
        before = self.t.snapshot()
        self.assertTrue(before["enabled"])
        p["console"]["state"].update(run_id=None, state_rev=6)
        self.feed(2,p)
        self.assertIsNone(self.t.nav)
        self.assertIsNone(self.t.snapshot()["robot"])
        with self.assertRaises(PermissionError):
            self.t.request("stop-A",before["context"])
        late = sample(3,link="delayed")
        late["console"]["state"]["state_rev"]=7
        self.assertFalse(self.feed(3,late))
        self.assertEqual(self.t.snapshot()["status"],"no_run")

    def test_3b_ms_alignment(self):
        p = sample()
        p["video"]["stamp"]["capture_ms"] = 1001
        p["observation"]["capture_ms"] = 1001
        p["agv_now_ms"] = 1002
        self.assertTrue(self.feed(1,p))
        self.assertTrue(self.t.zones)

    def test_preview_and_request_only(self):
        p = sample()
        network(p)
        p["console"]["destination_available"] = False
        self.feed(1,p)
        s = self.t.snapshot()
        self.assertEqual(s["nav"]["stops"][1]["stop"],"stop-B")
        with self.assertRaises(PermissionError):
            self.t.request("stop-B",s["context"])
        self.assertFalse(self.log)
        p = sample(2)
        network(p)
        self.feed(2,p)
        s = self.t.snapshot()
        self.assertTrue(s["enabled"],s["status"])
        self.assertFalse(self.log)
        with self.assertRaises(PermissionError):
            self.t.request("area-B",s["context"])
        self.t.request("stop-B",s["context"])
        self.assertEqual(self.log[0]["destination_id"],"stop-B")
        self.assertNotIn("op",self.log[0])
        with self.assertRaises(PermissionError):
            self.t.request("stop-B",s["context"])
        self.now += .6
        with self.assertRaises(PermissionError):
            self.t.request("stop-A",s["context"])
        self.assertEqual(len(self.log),1)

    def test_mismatch_and_no_registration(self):
        p=sample()
        network(p)
        p["registration"]["ref"]="another"
        self.feed(1,p)
        self.assertIsNone(self.t.nav["edges"][0]["a"])
        p["graph"]["map_version"]="other"
        self.assertFalse(self.feed(2,p))
        self.assertIsNone(self.t.nav)

    def test_no_synthetic_requests_in_default_or_playback(self):
        p = sample()
        network(p)
        for mode in ("live", "replay", "double"):
            t = Twin(self.log.append) if mode == "live" else simulated_twin(self.log.append)
            self.assertTrue(t.receive(t.switch(mode), 1, **p))
            s = t.snapshot()
            self.assertFalse(s["enabled"])
            with self.assertRaises(PermissionError):
                t.request("stop-B", s["context"])
        self.assertFalse(self.log)

    def test_revision_across_reconnect_and_run(self):
        def push(i, rev, blocked=False, link="c", run="r", version="V"):
            p = sample(i, link=link, run=run)
            network(p)
            g = p["graph"]
            g.update(revision=rev, map_version=version)
            state = p["console"]["state"]
            state["map_version"] = version
            edge = g["segments"][0]
            edge.update(blocked=blocked, available=not blocked)
            p["plan"] = dict(state, schema="navigation/preview/1", revision=rev,
                             approved=False, source=g["source"], stop_id="stop-B",
                             segments=[dict(edge, stop_id="stop-B")])
            self.feed(i, p)
            return self.t.snapshot()

        def check_blocked(s):
            self.assertEqual(s["nav"]["edges"][0]["status"], "blocked")
            self.assertFalse(s["nav"]["route"])

        def rejected(s):
            self.assertEqual(s["status"], "old_graph")
            self.assertIsNone(s["nav"])
            self.assertFalse(s["enabled"])
            with self.assertRaises(PermissionError):
                self.t.request("stop-B", s["context"])

        initial = push(1, 10, True)
        check_blocked(initial)
        rejected(push(2, 9))
        for i, run in [(3, "r"), (6, "next")]:
            with self.subTest(run=run):
                s = push(i, 9, link="new", run=run)
                rejected(s)
                self.assertIsNone(s["robot"])
                self.assertEqual(s["info"]["observed_pixels"], 0)
                self.assertFalse(s["layers"]["areas"])
                check_blocked(push(i+1, 10, True, "new", run))
                rejected(push(i+2, 10, False, "new", run))
        fresh = push(9, 11, False, "new", "next")
        self.assertEqual(fresh["nav"]["route"], ["AB"])
        self.assertTrue(push(10, 11, False, "new", "next")["enabled"])
        with self.assertRaises(PermissionError):
            self.t.request("stop-B", initial["context"])
        new_map = push(11, 1, False, "new", "next", "V2")
        self.assertEqual(new_map["nav"]["route"], ["AB"])
        self.assertTrue(new_map["enabled"])
        self.assertFalse(self.log)

    def test_graph_source_and_stale_plan(self):
        first = sample()
        network(first)
        first["graph"].update(source="replay", revision=50)
        self.feed(1, first)
        other = sample(2)
        network(other)
        self.assertTrue(self.feed(2, other))
        self.assertTrue(self.t.snapshot()["enabled"])
        old = sample(3)
        network(old)
        old["plan"] = dict(schema="navigation/preview/1", revision=0)
        self.assertFalse(self.feed(3, old))
        s = self.t.snapshot()
        self.assertEqual(s["status"], "old_plan")
        self.assertFalse(s["enabled"])
        self.assertFalse(s["nav"]["route"])
        old["plan"] = dict(old["console"]["state"], schema="navigation/preview/1",
                           revision=1, source="synthetic", approved=False)
        old["console"]["state"]["run_id"] = "new"
        self.assertFalse(self.feed(4, old))
        self.assertEqual(self.t.status, "old_plan")
        self.assertFalse(self.t.snapshot()["enabled"])
        self.t.switch("double")
        self.g = self.t.switch("live")
        other["graph"]["revision"] = 0
        self.assertFalse(self.feed(4, other))
        self.assertEqual(self.t.status, "old_graph")

    def test_pacing_and_switch(self):
        def wait(dt):
            self.now += dt
        self.g = self.t.switch("double")
        paced(self.t,self.g,[(100+i*.05,sample(i)) for i in range(1,5)],lambda:self.now,wait)
        self.assertAlmostEqual(self.now,5.15)
        self.t.switch("replay")
        self.assertFalse(self.feed(8,sample(5)))
        self.assertEqual(self.t.viewer.accumulated_frames,0)
        self.assertIsNone(self.t.snapshot()["robot"])

    def test_loopback(self):
        with server(self.t) as http:
            thread = Thread(target=http.serve_forever,daemon=True)
            thread.start()
            try:
                url = f"http://127.0.0.1:{http.server_port}"
                self.assertIn(b"JETANK",urlopen(url).read())
                for path in ("/source","/request"):
                    with self.assertRaises(HTTPError) as exc:
                        urlopen(Request(url+path,data=b"{}"))
                    self.assertEqual(exc.exception.code,403)
            finally:
                http.shutdown()
                thread.join()

    @skipUnless(os.getenv("JETANK_HANDOFF"),"H required")
    def test_recorded_estimator(self):
        root = os.environ["JETANK_HANDOFF"]
        for key in ("e70c5bbb","f28c3539"):
            session=Session(key,root=root)
            expected=estimate_poses(session.iter_frames(),session.iter_motors(),"landmark")
            g=self.t.switch("replay")
            for i,(_,packet) in enumerate(islice(recording(root,key),100)):
                actual=next(expected)
                with patch.object(self.t,"apply",wraps=self.t.apply) as render:
                    self.t.receive(g,i,**packet)
                    self.assertEqual(render.call_args.args[1],actual)
                if i==0:
                    initial=self.t.viewer.observed.sum()
            self.assertGreater(self.t.viewer.observed.sum(),initial)
