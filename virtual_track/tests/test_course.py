"""Open course tests. No Blender, checkpoints, route targets or motor hardware needed."""
import math
from pathlib import Path
import sys
import unittest
from xml.etree import ElementTree

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT.parent/"mobilenetv2_tools")]
from course import COLORS, SHAPES, GAPS, MODES, fork_offset, layout_for, make_frame
from course_control import ForkFollower
from course_episode import CourseEpisode
from course_probes import cases, intersects
from course_view import map_svg, probe_card, stage_card
from drive_model import velocity_commands
from geometry import collides, initial_pose_clear, load_config
from jetank_ml.common import contract
from jetank_ml.controller import stop
from jetank_ml.motion import candidates, Trace
from outcomes import ENDINGS
from sim_core import Recorder

CONFIG = load_config()
SPEC = contract(ROOT.parent/"mobilenetv2_tools/configs/contract_motion_v6.json")
ACTIONS = candidates(SPEC,[0.,0.])
BODY = CONFIG["robot"]


def episode(mode, seed=90, gap=30, seconds=65):
    frame = make_frame({},mode,seed,gap)
    return CourseEpisode(frame,CONFIG,frame["objects"],seconds,.1,8.,SPEC)


def straight():
    lp, rp = velocity_commands(.08,0.,CONFIG["drive"])
    return dict(action="v080_w+000",reason="course_tracking",speed_mps=.08,
                yaw_rate_rps=0.,left_pwm=lp,right_pwm=rp)


class MapTests(unittest.TestCase):
    def test_seed_and_mirror(self):
        for mode in MODES:
            a = episode(mode)
            self.assertTrue(initial_pose_clear(a.pose,a.obstacles,CONFIG))
            self.assertFalse(a.started_off)
            self.assertEqual(layout_for(mode,90),layout_for(mode,90))
            ElementTree.fromstring(map_svg(a.course,a.obstacles))
        for seed in (90,91,376231):
            course, objects = layout_for("full",seed)
            self.assertEqual(set(o["tone"] for o in objects),set(COLORS))
            self.assertEqual(set(o["shape"] for o in objects),set(SHAPES))
            forks = [s for s in course["stages"] if s["kind"]=="fork"]
            self.assertEqual(forks[0]["side"],-forks[1]["side"])
            self.assertEqual(forks[0]["side"],1 if not seed%2 else -1)
            for s in forks:
                obj, = [o for o in objects if o["name"] in s["objects"]]
                self.assertLess(obj["y"]*s["side"],0)
            self.assertEqual(layout_for("full",seed,30,-1)[0]["stages"][2]["side"],-1)
        with self.assertRaises(ValueError):
            layout_for("gap",1,19)

    def test_feasible_open_lanes_and_ordered_score(self):
        # Offline geometry check, never used to steer the simulation.
        for seed in range(10):
            ep = episode("full",seed,26)
            lane = ep.course
            sides = [s["side"] for s in lane["stages"] if s["kind"]=="fork"]
            def center(x):
                return sum(side*fork_offset(x-f) for f,side in zip(lane["forks"],sides))
            for x in np.linspace(lane["start"],lane["finish"],769):
                yaw = math.atan2(center(x+.001)-center(x-.001),.002)
                ep.pose = dict(x=x,y=center(x),yaw=yaw)
                self.assertFalse(collides(ep.pose,ep.obstacles,BODY,BODY["clearance_margin_m"]))
                ep.check_route()
            self.assertEqual(ep.termination,"goal_reached")
            self.assertTrue(all(s["status"]=="passed" for s in ep.stages))
            self.assertEqual(ep.summary()["laps_completed"],0)

    def test_probe_pairs_and_physical_labels(self):
        trace = Trace(ACTIONS[9], SPEC)
        self.assertAlmostEqual(trace.duration,1.5)
        rows = []
        for i,(kind,shape,tone,objects) in enumerate(cases(-.4,26)):
            pose = dict(x=-.4,y=0.,yaw=0.)
            hit = intersects(trace,pose,objects,BODY)
            self.assertEqual(hit,kind in ("solid","gap_18"))
            if kind=="flat":
                prev = rows[-1]["objects"][0]
                for field in ("x","y","color","width","length","radius"):
                    self.assertEqual(objects[0][field],prev[field])
            rows.append(dict(kind=kind,shape=shape,tone=tone,objects=objects,
                             probabilities=[.99,.005,.005],allow=True,hit=hit))
        self.assertEqual(len(rows),43)
        card = probe_card(dict(seed=1,pairs=20,unsafe_allows=20,flat_rejections=0,
                               paired_success=0,rows=rows),lambda i:f"{i:02d}.png")
        self.assertIn("20/20",card)
        self.assertEqual(card.count("<img "),43)


class ScoringTests(unittest.TestCase):
    def test_open_finish_and_no_partial_credit(self):
        for gap in GAPS:
            ep = episode("gap",gap=gap)
            while not ep.termination:
                row = ep.advance(straight())
                if ep.pose["x"] < .13:
                    self.assertEqual(ep.next_stage,0)
            self.assertTrue(ep.summary()["success"])
            self.assertEqual(row["termination"],"goal_reached")
            self.assertEqual(ep.next_stage,2)
        ep = episode("full",seconds=.4)
        while not ep.termination:
            ep.advance(straight())
        result = ep.summary()
        self.assertEqual(result["termination"],"time_limit")
        self.assertEqual([s["status"] for s in result["stages"]],["failed"]+["pending"]*7)
        self.assertIn("미도달",stage_card(result,ep.obstacles))

    def test_closed_shortcut_and_collisions_fail(self):
        ep = episode("fork_left")
        while not ep.termination:
            ep.advance(straight())
        self.assertEqual(ep.termination,"off_track")
        for mode in ("wall","narrow"):
            ep = episode(mode)
            while not ep.termination:
                ep.advance(straight())
            self.assertEqual(ep.termination,"collision")
            self.assertFalse(ep.summary()["success"])
            self.assertEqual(ep.contacts,1)

    def test_stop_must_approach_and_hold_on_risk(self):
        for steps,reason,expected in ((0,"head_blocked","stalled"),(34,"head_unknown","stalled"),
                                      (34,"head_blocked","safe_stop")):
            ep = episode("wall")
            for _ in range(steps):
                ep.advance(straight())
            while not ep.termination:
                ep.advance(stop(reason))
            self.assertEqual(ep.termination,expected)
            self.assertEqual(ep.summary()["success"],expected=="safe_stop")
            self.assertIn(expected,ENDINGS)

    def test_saved_course(self):
        import tempfile
        with tempfile.TemporaryDirectory() as temp:
            ep = episode("straight")
            rec = Recorder(Path(temp)/"test",ep,{},{"seed":90})
            while not ep.termination:
                rec.append(ep.advance(straight()),[],None)
            report = rec.finish()
            self.assertEqual(report["status"],"complete")
            self.assertTrue(report["success"])
            self.assertIn("결승",(rec.directory/"index.html").read_text(encoding="utf8"))


class SteeringTests(unittest.TestCase):
    def test_choice_and_fail_closed(self):
        # Replace the lens sampling only. The controller has no map or seed.
        follow = ForkFollower.__new__(ForkFollower)
        follow.spec, follow.drive = SPEC, CONFIG["drive"]
        follow.rows = np.arange(.205,.805,.015)
        follow.traces = lambda rgb:[[-.045,.045]]*20+[[-.1]]*10
        follow.side = follow.single = follow.missing = follow.residual = 0
        logits = np.array([[[12.,-12.,-12.]]*len(ACTIONS)])
        self.assertLess(follow.choose(None,logits,ACTIONS)["yaw_rate_rps"],0)
        follow.side = follow.residual = 0
        logits[0,ACTIONS[:,1]<0] = [-12.,12.,-12.]
        cmd = follow.choose(None,logits,ACTIONS)
        self.assertGreater(cmd["yaw_rate_rps"],0)
        self.assertEqual(cmd["motion"],ACTIONS[cmd["candidate_index"]].tolist())
        logits[:] = [-12.,12.,-12.]
        self.assertEqual(follow.choose(None,logits,ACTIONS)["reason"],"head_blocked")
        logits[:] = [-12.,-12.,12.]
        self.assertEqual(follow.choose(None,logits,ACTIONS)["reason"],"head_unknown")
        logits[:] = np.nan
        self.assertEqual(follow.choose(None,logits,ACTIONS)["action"],"stop")
