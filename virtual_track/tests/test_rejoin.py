"""Closed-loop lab invariants without a GPU, Blender or external weights."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from geometry import load_config
from sim_core import Episode
from bypass import RoadPolicy
from jetank_ml.common import contract
from jetank_ml.controller import stop
from jetank_ml.motion import candidates
from outcomes import diagnostics, guide, stop_text


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.spec = contract(ROOT.parent/"mobilenetv2_tools/configs/contract_motion_v6.json")
        self.drive = load_config()["drive"]
        self.motions = candidates(self.spec, [0., 0.])
        self.logits = np.array([[[12., -12., -12.]] * len(self.motions)])
        self.road = dict(pwm=[.4,.4], cause="tracking", silhouettes=[])
        self.policy = RoadPolicy(self.spec, self.drive, .08, "stop", None, None)

    def choose(self):
        return self.policy.choose(self.logits, self.motions, self.road, [0.,0.])

    def test_real_steering_sign_and_candidate_gating(self):
        self.road["pwm"] = [.04,.4]
        command = self.choose()
        self.assertGreater(command["yaw_rate_rps"], 0.)
        self.assertEqual(command["motion"], self.motions[command["candidate_index"]].tolist())
        self.logits[0,self.motions[:,1]>0] = [-12.,12.,-12.]
        self.assertEqual(self.choose()["reason"], "no_safe_turn")
        for i, reason in [(1,"head_blocked"),(2,"head_unknown")]:
            self.logits.fill(-12.)
            self.logits[:,:,i] = 12.
            self.assertEqual(self.choose()["reason"], reason)
        self.logits.fill(float("nan"))
        self.assertEqual(self.choose()["action"], "stop")

    def test_empty_reference_keeps_the_same_steering(self):
        self.road["pwm"] = [.4,.1]
        reference = self.choose()
        self.logits[0] = [-12.,12.,-12.]
        self.assertEqual(self.choose()["reason"], "head_blocked")
        self.policy.mode = "road_only"
        self.assertEqual(self.choose()["motion"], reference["motion"])
        self.road.update(pwm=None, cause="track_lost")
        self.assertEqual(self.choose()["action"], "stop")

    def test_reacquisition_and_loss(self):
        self.road.update(pwm=None, cause="reacquire")
        self.assertEqual(self.choose()["reason"], "road_confirm")
        self.road.update(cause="track_lost")
        for i in range(3):
            self.assertEqual(self.choose()["reason"], "road_lost")
            self.assertEqual(self.policy.lost, i == 2)

    @patch("bypass.visible_obstacle", return_value=(.38,.06,.04))
    def test_detour_requires_consistency_and_clearance(self, _):
        self.policy.mode = "avoid"
        self.choose()
        self.assertIsNone(self.policy.target)
        self.assertLess(self.choose()["yaw_rate_rps"], 0.)
        self.assertEqual(self.policy.phase, "out")
        self.logits[0,self.motions[:,1]<0] = [-12.,-12.,12.]
        self.assertEqual(self.choose()["action"], "stop")
        self.assertFalse(self.policy.contact())

    @patch("bypass.visible_obstacle", return_value=(.37,-.08,.048))
    def test_only_one_recovery_after_observed_straight_approach(self, _):
        p = self.policy
        p.mode = "recover"
        self.assertFalse(p.contact())
        self.choose()
        self.choose()
        self.assertFalse(p.contact())
        p.x = .23
        self.assertTrue(p.contact())
        self.assertEqual(self.choose()["reason"], "contact_brake")
        p.elapsed = .3
        self.assertLess(self.choose()["speed_mps"], 0)
        self.assertFalse(p.contact())
        p.x = .01
        self.assertEqual(self.choose()["reason"], "contact_settle")
        p.elapsed = .5
        self.assertGreater(self.choose()["yaw_rate_rps"], 0.)
        self.assertTrue(p.summary()["backed_up"])
        self.assertFalse(p.contact())

    @patch("bypass.lane_offset", return_value=.05)
    @patch("bypass.visible_obstacle", return_value=(.40,.02,.035))
    def test_obstacle_on_right_of_offset_lane_passes_left(self, *_):
        self.policy.mode = "avoid"
        self.choose()
        self.assertGreater(self.choose()["yaw_rate_rps"], 0)
        self.assertEqual(self.policy.side, 1)

    @patch("bypass.lane_offset", return_value=.029)
    @patch("bypass.visible_obstacle", return_value=(.36,-.031,.026))
    def test_foot_fully_to_one_side_limits_outward_swing(self, *_):
        self.policy.mode = "avoid"
        self.choose()
        self.choose()
        self.assertLess(self.policy.offset, .15)
        self.assertGreaterEqual(self.policy.offset+.031, .1+.026+.025)

    def approach(self, side, x):
        p = self.policy
        p.mode = "avoid"
        p.side = side
        p.target = (.40, -.07*side, .035)
        p.phase = "along"
        p.x, p.y, p.offset = x, side*.115, .115
        self.road.update(pwm=[.1,.4], path=[[35.,216.],[12.,136.]])
        return p

    def test_open_bend_turns_before_line_disappears(self):
        p = self.approach(1, .29)
        self.assertGreater(self.choose()["yaw_rate_rps"], .7)
        self.assertEqual(p.phase, "return")
        self.assertEqual(p.turn, 1)
        # Even on the short bridge across occlusion, no unscored action.
        self.road.update(pwm=None, path=[], cause="track_lost")
        self.logits[0,self.motions[:,1]>0] = [-12.,12.,-12.]
        self.assertEqual(self.choose()["reason"], "no_safe_turn")
        p.elapsed = 1.3
        for _ in range(3):
            self.assertEqual(self.choose()["action"], "stop")
        self.assertTrue(p.lost)

    def test_inward_turn_waits_for_clearance(self):
        p = self.approach(-1,.33)
        self.assertAlmostEqual(self.choose()["yaw_rate_rps"],.2)
        self.assertEqual(p.phase, "along")
        p.yaw = .31
        self.assertEqual(self.choose()["yaw_rate_rps"], 0.)
        p.x = .53
        self.assertGreater(self.choose()["yaw_rate_rps"], .7)
        self.assertEqual(p.phase,"return")

    def test_stale_edge_cannot_initiate_a_blind_return(self):
        p = self.approach(1, .20)
        self.choose()
        p.clock, p.x = 1.5, .44
        self.road.update(pwm=None, path=[], cause="track_lost")
        self.assertEqual(self.choose()["action"], "stop")
        self.assertEqual(p.turn,0)

    def test_resumption_requires_sustained_road_and_current_heading(self):
        p = self.approach(1,.38)
        p.phase, p.elapsed, p.yaw = "return", 2.1, 1.5
        for _ in range(3):
            self.choose()
        self.road.update(pwm=None, cause="track_lost")
        self.choose()
        self.road.update(pwm=[.4,.4], cause="tracking")
        for _ in range(3):
            self.choose()
            self.assertEqual(p.phase,"return")
        self.choose()
        self.assertEqual(p.phase,"resumed")

    def test_bounded_reverse(self):
        self.policy.phase = "back"
        self.policy.elapsed = 4.7
        self.assertEqual(self.choose()["reason"], "maneuver_limit")
        self.assertTrue(self.policy.failed)


class ResultTests(unittest.TestCase):
    frame = {"pose":{"x":0., "y":0., "yaw":0.},
             "layout":{"points":[[0.,0.],[2.,0.],[2.,2.],[0.,2.]]}}

    def test_stall_is_not_a_collision(self):
        episode = Episode(self.frame, load_config(), [], seconds=10.)
        rows = [episode.advance(stop("head_unknown")) for _ in range(80)]
        self.assertEqual(episode.termination, "stalled")
        result = dict(episode.summary(), **diagnostics(rows))
        self.assertAlmostEqual(result["since_last_cm_s"], 8.)
        self.assertFalse(result["collision"])
        self.assertIn("80장", stop_text(result))
        self.assertIn("no_route_progress", guide())

    def test_stop_tail_excludes_earlier_stops(self):
        cmds = [stop("road_confirm"), dict(action="go",reason="rejoin_tracking"),
                stop("head_blocked"), stop("head_unknown"), stop("head_blocked")]
        result = diagnostics([{"command":c} for c in cmds])
        self.assertEqual(result["final_stop_reason"], "head_blocked")
        self.assertEqual(result["final_stop_frames"], 3)
        self.assertEqual(sum(result["stop_reasons"].values()), 4)

    def test_pass_requires_obstacle_behind_rear_even_in_a_curve(self):
        frame = dict(self.frame, placement={"along_m":.35},
                     objects=[dict(shape="sphere",radius=.04,x=.35,y=0.)])
        episode = Episode(frame, load_config(), [])
        episode.pose.update(x=.56, yaw=np.pi/2)
        episode.on_time = .5
        episode.advance(stop("head_blocked"))
        self.assertIsNone(episode.passed_at)
        episode.pose["yaw"] = 0.
        episode.advance(stop("head_blocked"))
        self.assertIsNotNone(episode.passed_at)

    def test_collision_stays_counted_after_continuation(self):
        obstacle = {"shape":"box","x":.24,"y":0.,"length":.02,"width":.4}
        episode = Episode(self.frame, load_config(), [obstacle], seconds=10.)
        while not episode.termination:
            episode.advance(dict(action="go",reason="tracking",left_pwm=.45,right_pwm=.45))
        self.assertEqual(episode.termination, "collision")
        episode.termination = None
        episode.advance(stop("contact_brake"))
        episode.termination = "lap_complete"
        result = episode.summary()
        self.assertEqual(result["contacts"], 1)
        self.assertTrue(result["collision"])
        self.assertFalse(result["success"])
