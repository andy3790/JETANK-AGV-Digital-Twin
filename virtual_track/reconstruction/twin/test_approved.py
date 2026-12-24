"""Read fixed R dependencies into an isolated temporary test runtime under artifacts."""
from contextlib import contextmanager
from io import BytesIO
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from zipfile import ZipFile

import cv2
import numpy as np

from . import Twin
from .server import server
from .test_twin import sample


@contextmanager
def approved():
    repo = Path(os.environ["JETANK_ROAD"]).resolve()
    refs = {
        "596bb8e0e3fad936d816aef072ac2c659b11388a":
            ("console","control","edge","storage","transport","video"),
        "e570c01a05b67f31c4c7a75d57a5f2df6303ec25": ("areas",),
        "7e72989f7207585eb374e1daac2cc0155b674685": ("navigation",)
    }
    with TemporaryDirectory(dir=os.environ["JETANK_CONSOLE_ARTIFACTS"]) as tmp:
        for ref, components in refs.items():
            archive = subprocess.check_output([
                "git","-c","safe.directory="+repo.as_posix(),"-C",str(repo),
                "archive","--format=zip",ref,*["agv_system/"+part for part in components]])
            with ZipFile(BytesIO(archive)) as files:
                files.extractall(tmp)
        sys.path.insert(0,tmp)
        try:
            yield
        finally:
            sys.path.remove(tmp)


def synthetic():
    from agv_system.navigation.demo import JOB, example, position
    from agv_system.navigation import BlockEvent, TURNS
    from agv_system.video.stream import FrameStamp, VideoFrame
    from agv_system.areas import AreaObserver
    from agv_system.edge import Frame
    graph=example()
    graph.block(BlockEvent(JOB,"JB",1,True))
    graph.annotate(environment_id="demo", map_version="v1", registration_ref="test",
                   xy_W={"A":[0,0],"J":[.25,0],"K":[.25,-.4],"B":[.5,-.4]})
    plan=graph.preview(JOB,position(),"stop-B",agv_now_ms=45010,supported_turns=TURNS)
    packet=sample(900,"boot","job")
    state=packet["console"]["state"]
    state.update(environment_id="demo",map_version="v1")
    packet["console"]["last_confirmed"]="합성 대역"
    frame=np.full((224,224,3),210,np.uint8)
    frame[:,108:116]=0
    frame[150:195,65:99]=(175,126,51)
    obs=AreaObserver()
    for i in range(898,901):
        observation=obs.observe(Frame("boot",i,i*50,frame))
    video=VideoFrame(FrameStamp("boot",900,45000),cv2.imencode(".jpg",frame)[1].tobytes())
    packet.update(graph=graph.snapshot(),plan=plan,registration=dict(state,ref="test"),
                  video=video,observation=observation)
    return packet


@unittest.skipUnless(os.getenv("JETANK_ROAD"),"approved R revisions required")
class Contracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = approved()
        cls.env.__enter__()
        cls.addClassCleanup(cls.env.__exit__,None,None,None)

    def test_graph(self):
        t=Twin()
        p=synthetic()
        self.assertTrue(t.receive(t.generation,1,**p))
        self.assertTrue(t.zones)
        self.assertEqual(t.nav["route"],["AJ","JK","KB"])
        edges={e["id"]:e for e in t.nav["edges"]}
        self.assertEqual(edges["JB"]["status"],"blocked")
        self.assertEqual(edges["AB"]["status"],"candidate")
        self.assertIsNotNone(edges["AJ"]["a"])
        self.assertFalse(t.snapshot()["enabled"])
        p["plan"]["revision"]-=1
        t.receive(t.generation,2,**p)
        self.assertFalse(t.nav["route"])

    def test_optional_pc(self):
        from agv_system.console.test_console import LocalIntegration
        rpi=LocalIntegration()
        self.addCleanup(rpi.doCleanups)
        rpi.setUp()
        view=rpi.until(lambda v:v["current"] and v["storage"]["can_open"])
        rpi.command("CLAIM",view)
        view=rpi.until(lambda v:v["enabled"] and v["storage"]["can_open"])
        rpi.command("OPEN_RUN",view,environment="mat",map="v1")
        view=rpi.until(lambda v:v["storage"]["opened"] and v["zero_confirmed"])
        t=Twin()
        with server(t) as pc:
            worker=Thread(target=pc.serve_forever,kwargs={"poll_interval":.01})
            worker.start()
            try:
                t.receive(t.generation,1,view)
                self.assertEqual(t.snapshot()["state"]["run_id"],view["state"]["run_id"])
            finally:
                pc.shutdown()
                worker.join()
        after=rpi.command("SET_MODE",rpi.poll(),mode="AUTO")
        self.assertEqual(after["state"]["state"],"AUTO_READY")
        self.assertIsNone(after["state"]["mission_id"])
        self.assertEqual(after["state"]["run_id"],view["state"]["run_id"])
        self.assertFalse(rpi.destinations)
        self.assertTrue(after["owner"])
        self.assertTrue(after["zero_confirmed"])
