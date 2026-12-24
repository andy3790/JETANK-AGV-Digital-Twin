"""No camera, MQTT service, or motors. Exercise the actual field coordinator."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock,patch

from .agent import Field
from .approach import FrontTrip
from .course import plan,checked
from .fastest import PADS,fastest
from .session import Mission


class Routes(unittest.TestCase):
    def test_all_pairs_and_directions(self):
        for start in PADS:
            for goal in PADS:
                if goal==start:
                    continue
                for heading in ("cw","ccw"):
                    s = fastest(goal,heading,.75,origin=start)
                    self.assertEqual(checked(s),s)
                    self.assertEqual(s["path"][0],start)
                    self.assertEqual(s["path"][-1],goal)
                    self.assertEqual(bool(s["pivot"]),heading!=s["direction"])
                    self.assertNotIn("inner",s["path"])
                    self.assertNotIn("outer",s["path"])

    def test_cost_ceiling_and_blockage(self):
        self.assertEqual(fastest("red","ccw",.75)["pivot"],"LEFT")
        self.assertIsNone(fastest("red","ccw",.4,ceiling=.4)["pivot"])
        self.assertTrue(fastest("blue","ccw",1.)["pivot"])
        self.assertIsNone(fastest("purple","ccw",1.)["pivot"])
        # One cold start, one physical turn, one warm transition, one edge.
        self.assertEqual(fastest("green","cw",.75,origin="orange")["seconds"],22.73)
        self.assertTrue(fastest("blue","ccw",.75)["pivot"])
        self.assertNotIn("red",fastest("blue","cw",.75,["red-home","outer-home"])["path"])
        self.assertEqual(fastest("red","cw",.75,["red-home"])["red"],"LEFT")
        with self.assertRaises(ValueError):
            fastest("blue","ccw",.75,["start-orange","start-red","start-outer"])
        s = fastest("blue","ccw",.75)
        for key,val in (("direction","ccw"),("seconds",0),("pivot","RIGHT"),("path",[])):
            with self.assertRaises(ValueError):
                checked(dict(s,**{key:val}))

    def test_departure_marker_order(self):
        for cw,order in ((True,("home","red","blue","purple","green","orange")),
                         (False,("home","orange","green","purple","blue","red"))):
            for i,start in enumerate(order):
                t = FrontTrip("home",.75,clockwise=cw,departure=start)
                self.assertEqual(t.next_pad(),order[(i+1)%6])
                self.assertEqual(t.index,((0,1,1,2,3,4) if cw else (0,1,2,2,3,4))[i])

    def test_all_pairs_synthetic_marker_passages(self):
        for origin in PADS:
            for goal in PADS:
                if origin==goal:
                    continue
                for heading in ("cw","ccw"):
                    route = fastest(goal,heading,.75,origin=origin)
                    cw = route["direction"]=="cw"
                    wrap = "home" in route["path"][1:-1]
                    trip = FrontTrip(goal,.75,clockwise=cw,departure=origin,wrap=wrap)
                    markers = list(zip(trip.order,trip.width))
                    sequence = markers[trip.index:]+(markers if wrap else [])
                    i = 0
                    for key,width in sequence:
                        frames = [key]*round(width/.0375)+["-"]*(15 if cw and key=="red" else 42)
                        for mark in frames:
                            i += 1
                            if cw:
                                arm = key if key in ("green","red") else "-"
                            else:
                                arm = {"blue":"green","yellow":"red"}.get(key,"-")
                            status = trip.observe(i*.05,mark,arm)
                            if status!="seen":
                                break
                            trip.applied((trip.limit,trip.limit))
                        if status!="seen":
                            break
                    self.assertEqual(status,"finish",route)
                    self.assertFalse(trip.wrap)
                    self.assertAlmostEqual(trip.limit,.28)

    def test_no_mid_curve_reverse(self):
        t = FrontTrip("home",.75)
        self.assertEqual(t.redirect("orange",1.),("direct","orange"))
        self.assertEqual(t.goal,"orange")
        t = FrontTrip("home",.75)
        t.exits["orange"] = t.s = .7
        t.index = 1
        self.assertEqual(t.redirect("orange",1.),("pivot","green"))
        self.assertEqual(t.goal,"green")
        t.braking=True
        self.assertIsNone(t.redirect("red",1.))
        u = FrontTrip("home",.75,clockwise=True,departure="green")
        self.assertEqual(u.redirect("red",1.),("lap","orange"))
        self.assertTrue(u.wrap)
        u.index=5
        u.exits={"yellow":0.}
        self.assertEqual(u.observe(1.,"-","-"),"seen")
        self.assertFalse(u.wrap)
        self.assertEqual(u.next_pad(),"red")
        self.assertFalse(u.past)


class Chain(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.m = Mission("demo",0,True)
        self.f = Field.__new__(Field)
        self.f.prefix = str(self.root/"demo")
        self.f.trial = None
        self.f.watch = self.root/"demo.watch"
        self.f.lock = Mock()
        self.f.lock.fileno.return_value = 4
        self.f.proc = self.f.sent = None
        self.f.resume = self.f.paired = None
        self.f.terminal = False

    def cmd(self,op,now=.1,**extra):
        d = self.m.report(now)
        p = dict(op=op,owner="a"*32,seq=d["seq"],token=d["token"],session=d["session"])
        p.update(extra)
        self.m.command(p,now)

    def launch(self,spec):
        for op in ("reserve","start"):
            self.cmd(op,spec=spec,interactive=True)
        self.assertEqual(self.m.phase,"driving")
        self.assertLess(len(json.dumps(self.m.report(.1))),1600)

    def test_scope(self):
        self.launch(plan("home"))
        self.cmd("target",goal="red",token="wrong")
        self.cmd("target",goal="red",seq=-1)
        self.cmd("target",goal="inner")
        self.assertIsNone(self.m.target)
        self.cmd("target",goal="orange")
        self.cmd("target",goal="green")
        self.assertEqual(self.m.target,"orange")
        self.cmd("stop")
        self.assertEqual(self.m.phase,"stopping")

    def finish(self,rest=True):
        self.f.proc=Mock(returncode=0)
        self.f.proc.poll.return_value=0
        for ext,data in ((".done","finish"),(".rest","8 0.5")):
            if ext!=".rest" or rest:
                Path(self.f.prefix+ext).write_text(data)

    def test_actual_profile_and_fresh_echo(self):
        m,f = self.m,self.f
        self.launch(fastest("red","ccw",.75))
        with patch("agv_system.phase12.agent.subprocess.Popen") as child:
            child.return_value.poll.return_value=None
            f.pump(m,.11)
            cfg=json.loads((self.root/"demo.route").read_text())
            self.assertEqual(cfg["profile"],"pivot_only")
            self.assertEqual(cfg["cruise"],.44)
            self.assertEqual(cfg["follow"],.75)
            (self.root/"demo.done").write_text("finish")
            (self.root/"demo.rest").write_text("8 0.5")
            f.pump(m,.19)
            self.assertEqual(m.leg,"turn")
            (self.root/"demo.released").touch()
            def move(key):
                f.prefix=str(self.root/key)
                f.watch=Path(f.prefix+".watch")
                f.sent=f.paired=None
            with patch("agv_system.phase12.agent.time.monotonic",return_value=.2), \
                    patch("agv_system.phase12.agent.proof",return_value=True), \
                    patch.object(f,"prepare",side_effect=move) as prepare:
                f.pump(m,.2)
                prepare.assert_called_once()
                self.assertEqual(m.leg,"road")
                f.pump(m,.21)
                self.assertFalse((self.root/"demo.next").exists())
                self.cmd("echo",.3)
                f.pump(m,.31)
                self.assertEqual(child.call_count,1)
                key=(self.root/"demo.next").read_text()
                self.assertEqual((self.root/(key+".watch")).read_text(),"0.3 seen")
                cfg=json.loads((self.root/(key+".route")).read_text())
                self.assertEqual((cfg["direction"],cfg["goal"],cfg["cruise"]),("cw","red",.75))

    def test_paired_failure_never_starts_road(self):
        self.launch(fastest("red","ccw",.75))
        with patch("agv_system.phase12.agent.subprocess.Popen") as child:
            child.return_value.poll.return_value=None
            self.f.pump(self.m,.11)
            (self.root/"demo.done").write_text("finish")
            (self.root/"demo.rest").write_text("8 0.5")
            (self.root/"demo.released").touch()
            (self.root/"demo-motor.log").write_text("TRACE []")
            self.f.pump(self.m,.2)
            self.assertEqual(self.m.phase,"stopping")
            self.assertFalse((self.root/"demo.next").exists())
            self.assertEqual(child.call_count,1)

    def test_cancel_between_legs_stops_waiting_pair(self):
        self.launch(fastest("red","ccw",.75))
        f = self.f
        f.proc = Mock()
        f.proc.poll.return_value = None
        f.resume = str(self.root/"turn")
        f.after = .2
        self.m.leg = "road"
        self.cmd("stop",.21)
        f.pump(self.m,.22)
        self.assertTrue((self.root/"turn.watch").read_text().endswith(" cancel"))
        self.assertFalse((self.root/"turn.next").exists())
        self.assertFalse((self.root/"demo.route").exists())

    def test_live_ack_and_stop_before_reverse(self):
        m,f=self.m,self.f
        self.launch(plan("home"))
        self.cmd("target",goal="orange")
        f.redirect(m)
        self.assertEqual((self.root/"demo.target").read_text(),"0.1 orange")
        (self.root/"demo.choice").write_text("orange pivot green")
        self.finish()
        with patch("agv_system.phase12.agent.proof",return_value=True),patch.object(f,"prepare"):
            f.pump(m,.2)
            self.assertEqual((m.leg,m.active["origin"],m.active["goal"]),("turn","green","orange"))
            self.assertEqual(m.spec["goal"],"home")
            self.cmd("stop",.22)
            f.pump(m,.23)
            self.assertEqual(m.phase,"stopped")

    def test_missing_rest_zero_or_link(self):
        for fault in ("rest","zero","link"):
            self.m=Mission("demo",0,True)
            self.launch(fastest("red","ccw",.75))
            self.finish(fault!="rest")
            with patch("agv_system.phase12.agent.proof",return_value=fault!="zero"), \
                    patch.object(self.f,"prepare") as prepare:
                self.f.pump(self.m,2 if fault=="link" else .2)
                prepare.assert_not_called()
                self.assertEqual(self.m.reason,fault)
