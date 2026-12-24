"""Synthetic motion, mocked observations and estimator contract tests."""

import math
import unittest
from unittest.mock import patch

import numpy as np

from virtual_track.reconstruction.pose import _estimate, estimate_poses
from virtual_track.reconstruction.pose._drive import _DRIVE, _integrate, MotorTimeline, Travel
from virtual_track.reconstruction.pose._landmarks import Landmarks, _edge


BLANK = np.zeros((224, 224, 3), np.uint8)


def frame(i, time=None, image=BLANK, color=None):
    return dict(frame_id=i, session_key="s", capture_mono_s=i * 0.05 if time is None else time,
                bgr=image, valid=image is not None, landmark=color, path_px=[])


def motor(time, left=0.0, right=0.0, action="set_motors_returned"):
    return dict(session_key="s", mono_s=time, seq=1, action=action, frame_id=99,
                left_pwm=left, right_pwm=right)


def pair(dx=0.003, dy=0.0, yaw=0.0, n=60, residual=0.2):
    return dict(valid=True, reason="ok", dx_W=dx, dy_W=dy, dyaw_rad=yaw,
                residual_px=residual, inliers=n)


def replay(frames, motors=(), method="pwm"):
    return list(estimate_poses(iter(frames), iter(motors), method))


def xyz(pose):
    return pose["x_W"], pose["y_W"], pose["yaw_rad"]


class TravelLimitTests(unittest.TestCase):
    def check_bridge(self, events, switch, end, valid):
        for method in ("fused", "landmark"):
            for times in ((0, end), (0, switch, end)):
                with self.subTest(method=method, times=times):
                    frames = [frame(i, t) for i, t in enumerate(times)]
                    last = replay(frames, events, method)[-1]
                    self.assertEqual(last["valid"], valid)
                    if not valid:
                        self.assertEqual(last["reason"], "flow_timeout")
                        self.assertEqual(last["source"], "unknown")
                        self.assertEqual(last["confidence"], 0.0)
                        self.assertEqual(xyz(last), (None, None, None))

    def test_opposite_pwm_turns_between_captures(self):
        events = [motor(0, -1, 1), motor(0.29, 1, -1)]
        timeline = MotorTimeline(events)
        timeline.advance(0, "s")
        step, _, travel = timeline.advance(0.58, "s")
        self.assertAlmostEqual(step[2], 0.265305755)
        self.assertAlmostEqual(travel.turn_rad, 0.72147291)
        self.assertEqual(travel.distance_W, 0)
        self.check_bridge(events, 0.29, 0.58, False)

    def test_turn_limit_includes_reversal_inside_second_command(self):
        # Even summing the absolute *event* yaw increments gives only
        # 0.242 rad in the 0.38 s case. The angular velocity changes sign
        # during the second command, taking total rotation past 0.35 rad.
        for sign in (-1, 1):
            for switch, valid in ((0.18, True), (0.19, False)):
                events = [motor(0, -sign, sign), motor(switch, sign, -sign)]
                self.check_bridge(events, switch, 2 * switch, valid)

    def test_distance_limit_in_both_directions(self):
        # Forwards after reverse, then reverse after a running start. Net
        # translation is under 0.02 W in all four cases.
        cases = [
            ([motor(0, -1, -1), motor(0.29, 1, 1)], 0.29, 0.58, 0.59),
            ([motor(-0.7, 1, 1), motor(0, 1, 1), motor(0.2, -1, -1)], 0.2, 0.54, 0.55),
        ]
        for events, switch, inside, outside in cases:
            for end, valid in ((inside, True), (outside, False)):
                timeline = MotorTimeline(events)
                self.assertEqual(timeline.advance(0, "s")[2], Travel())
                step, _, travel = timeline.advance(end, "s")
                self.assertLess(math.hypot(*step[:2]), 0.02)
                self.assertLess(travel.turn_rad, 0.01)
                self.assertEqual(travel.distance_W <= 0.08, valid)
                self.check_bridge(events, switch, end, valid)

    def test_weak_visual_blend_cannot_hide_motor_travel(self):
        events = [motor(-0.7, -1, 1), motor(0, -1, 1)]
        weak = pair(dx=0, yaw=-0.1, n=8, residual=1.39)
        with patch.object(_estimate, "estimate_pair", return_value=weak):
            for method in ("fused", "landmark"):
                self.assertTrue(replay([frame(0), frame(1, 0.14)], events, method)[-1]["valid"])
                lost = replay([frame(0), frame(1, 0.143)], events, method)[-1]
                self.assertEqual(lost["reason"], "flow_timeout")

    def test_limits_are_strict_and_reset_on_reliable_observation(self):
        for over in (Travel(math.nextafter(0.08, math.inf), 0),
                     Travel(0, math.nextafter(0.35, math.inf))):
            gap = _estimate._Gap()
            self.assertFalse(gap.expired(0.1, Travel(0.08, 0.35), False, True))
            self.assertFalse(gap.expired(0.1, Travel(), True, True))
            self.assertFalse(gap.expired(0.1, Travel(0.08, 0.35), False, True))
            self.assertTrue(_estimate._Gap().expired(0.1, over, False, True))


class CoverageTests(unittest.TestCase):
    def test_initial_wait_is_part_of_blind_time(self):
        for method in ("fused", "landmark"):
            for times in ((0, 0.15, 0.65), (0, 0.10, 0.15, 0.65)):
                with self.subTest(method=method, times=times):
                    frames = [frame(i, t) for i, t in enumerate(times)]
                    rows = replay(frames, [motor(0.15)], method)
                    if len(rows) == 4:
                        self.assertEqual(rows[1]["reason"], "awaiting_motion")
                        self.assertFalse(rows[1]["valid"])
                        self.assertAlmostEqual(rows[1]["blind_s"], 0.10)
                    self.assertAlmostEqual(rows[-2]["blind_s"], 0.15)
                    self.assertAlmostEqual(rows[-1]["blind_s"], 0.65)
                    self.assertEqual(rows[-1]["reason"], "flow_timeout")
                    self.assertFalse(rows[-1]["valid"])

    def test_startup_grace_does_not_restart_on_each_wait(self):
        for method in ("fused", "landmark"):
            frames = [frame(i, t) for i, t in enumerate((0, 0.08, 0.16, 0.17, 0.22))]
            at_limit = replay(frames, [motor(0.16)], method)
            self.assertTrue(at_limit[2]["valid"])
            late = replay(frames, [motor(0.17)], method)
            self.assertEqual(late[2]["reason"], "awaiting_motion")
            self.assertAlmostEqual(late[2]["blind_s"], 0.16)
            self.assertEqual(late[3]["reason"], "no_motion_prior")
            self.assertFalse(late[-1]["valid"])

    def test_wait_disallows_extended_pwm_only_bridge(self):
        # Even uninterrupted fresh reports after startup cannot retroactively
        # supply coverage for the initial wait.
        frames = [frame(i, t) for i, t in enumerate((0, 0.1, 0.15, 0.3, 0.45, 0.6, 0.61))]
        for method in ("fused", "landmark"):
            events = [motor(t) for t in (0.15, 0.3, 0.45, 0.6)]
            rows = replay(frames, events, method)
            self.assertTrue(rows[-2]["valid"])
            self.assertEqual(rows[-1]["reason"], "flow_timeout")
            self.assertAlmostEqual(rows[-1]["blind_s"], 0.61)
            self.assertTrue(replay(frames, [motor(0)] + events, method)[-1]["valid"])

    def test_expiry_retains_only_the_covered_prefix(self):
        expiry = 0.21 + 1.0
        for pwm in ((-1, 1), (-1, -1)):
            def timeline():
                drive = MotorTimeline([motor(0.21, *pwm)])
                drive.advance(1.0, "s")
                drive.advance(1.05, "s")
                return drive

            before = timeline().advance(math.nextafter(expiry, 0), "s")
            at = timeline().advance(expiry, "s")
            self.assertIsNotNone(before[0])
            self.assertIsNotNone(at[0])
            self.assertAlmostEqual(at[1], 0.2)
            if pwm == (-1, 1):
                self.assertAlmostEqual(at[2].turn_rad, 0.399120517)
            else:
                self.assertGreater(at[2].distance_W, 0.039)
            for end in (math.nextafter(expiry, math.inf), 1.22, 1.35):
                drive = timeline()
                self.assertEqual(drive.advance(end, "s"), (None, 0.0, at[2]))
                self.assertEqual(drive.advance(end + 0.1, "s"), (None, 0.0, Travel()))

    def test_replacement_exactly_at_expiry_keeps_braking(self):
        # A report at the boundary leaves no unobserved interval.
        events = [motor(0.21, -1, 1), motor(1.21, action="stop_returned")]
        drive = MotorTimeline(events)
        drive.advance(1.05, "s")
        step, quality, travel = drive.advance(1.25, "s")
        self.assertGreater(quality, 0)
        self.assertGreater(step[2], 0.4)
        self.assertAlmostEqual(step[2], travel.turn_rad)

    def expiry_replay(self, method, pwm, first_pair_end, middle):
        events = [motor(0.21, *pwm), motor(1.22, action="stop_returned")]
        times = [first_pair_end - 0.05, first_pair_end, *middle, 1.22, 1.27]
        pairs = [pair(dx=0)] + [dict(valid=False, reason="no_consensus")] * (len(times) - 2)
        with patch.object(_estimate, "estimate_pair", side_effect=pairs):
            return replay([frame(i, t) for i, t in enumerate(times)], events, method)

    def test_expiry_preserves_turn_and_distance_limits(self):
        for method in ("fused", "landmark"):
            for pwm, end in (((-1, 1), 1.05), ((-1, -1), 0.85)):
                for middle in ([], [1.20], [1.21], [1.215]):
                    with self.subTest(method=method, pwm=pwm, middle=middle):
                        rows = self.expiry_replay(method, pwm, end, middle)
                        self.assertTrue(rows[1]["valid"])
                        for row in rows[-2:]:
                            self.assertFalse(row["valid"])
                            self.assertEqual(row["reason"], "flow_timeout")
                            self.assertEqual(row["confidence"], 0)
                            self.assertEqual(xyz(row), (None, None, None))

    def test_short_expiry_gap_is_unpublished_and_propagated_once(self):
        for method in ("fused", "landmark"):
            for pwm, end in (((-1, 1), 1.10), ((-1, -1), 0.93)):
                whole = self.expiry_replay(method, pwm, end, [])
                split = self.expiry_replay(method, pwm, end, [1.21])
                for rows in (whole, split):
                    self.assertEqual(rows[-2]["reason"], "missing_motion")
                    self.assertFalse(rows[-2]["valid"])
                    self.assertTrue(rows[-1]["valid"])
                    self.assertAlmostEqual(rows[-1]["blind_s"], 1.27 - end)
                # Only 10 ms lack a report. Extrapolate just these 10 ms
                # from the first pair. The fresh stop starts at 1.22 s.
                expected = np.array(xyz(split[2])) + np.array(xyz(whole[1])) * (0.01 / 0.05)
                np.testing.assert_allclose(xyz(whole[-1]), expected, atol=1e-12, rtol=0)
                np.testing.assert_allclose(xyz(whole[-1]), xyz(split[-1]), atol=1e-12, rtol=0)


class StartupMotionTests(unittest.TestCase):
    def run_gap(self, method, pwm, middle, *, resume=1.15625, command=None, tail=(1.21875,)):
        report = (motor(resume, action="stop_returned") if command is None
                  else motor(resume, *command))
        events = [motor(0.125, *pwm), dict(report, seq=2)]
        times = (1., *middle, *tail)
        return replay([frame(i, t) for i, t in enumerate(times)], events, method)

    def test_signed_prefix_survives_startup_wait_exactly_once(self):
        expiry = 1.125
        schedules = ((), (expiry,), (math.nextafter(expiry, 1.),),
                     (math.nextafter(expiry, math.inf),), (expiry, 1.14, 1.15))
        # Signed model increments from 1.0 to expiry, excluding warm-up.
        cases = [
            ((-1., 1.), (0., 0., 0.311898812530)),
            ((1., -1.), (0., 0., -0.311898812530)),
            ((1., 1.), (0.023654914811, 0.000028606848, -0.002366952009)),
            ((-1., -1.), (-0.031189881253, 0., 0.)),
        ]
        for method in ("fused", "landmark"):
            for pwm, expected in cases:
                for middle in schedules:
                    with self.subTest(method=method, pwm=pwm, middle=middle):
                        rows = self.run_gap(method, pwm, (*middle, 1.15625))
                        for row in rows[1:-1]:
                            if row["capture_mono_s"] <= expiry:
                                self.assertTrue(row["valid"])
                            else:
                                self.assertEqual(row["reason"], "awaiting_motion")
                                self.assertEqual(row["source"], "unknown")
                                self.assertFalse(row["valid"])
                                self.assertEqual(xyz(row), (None, None, None))
                                self.assertEqual(row["confidence"], 0.)
                        self.assertEqual(rows[-2]["blind_s"], 0.15625)
                        last = rows[-1]
                        self.assertTrue(last["valid"])
                        self.assertGreater(last["confidence"], 0.)
                        self.assertEqual(last["blind_s"], 0.21875)
                        np.testing.assert_allclose(xyz(last), expected, atol=1e-12, rtol=0)

    def test_turn_then_reverse_in_same_interval_uses_rotated_axes(self):
        # The new command starts after the gap but before the waiting frame.
        # Both covered parts must reach the next pose, in chronological order.
        angle = 0.311898812530
        reverse = replay([frame(i, t) for i, t in enumerate((1.140625, 1.15625, 1.21875))],
                         [motor(1.140625, -1, -1)])[-1]["x_W"]
        expected = (reverse * math.cos(angle), reverse * math.sin(angle), angle)
        for method in ("fused", "landmark"):
            for middle in ((1.15625,), (1.125, 1.140625, 1.15625)):
                rows = self.run_gap(method, (-1, 1), middle, resume=1.140625, command=(-1, -1))
                self.assertTrue(rows[-1]["valid"])
                np.testing.assert_allclose(xyz(rows[-1]), expected, atol=1e-12, rtol=0)

    def test_flow_across_gap_replaces_partial_motion(self):
        for method in ("fused", "landmark"):
            with patch.object(_estimate, "estimate_pair", side_effect=[
                pair(dx=0.002, yaw=-0.01), dict(valid=False, reason="no_consensus")
            ]):
                rows = self.run_gap(method, (-1, 1), (1.15625,))
            self.assertEqual(rows[1]["source"], "flow")
            self.assertEqual(rows[1]["pwm_quality"], 0.)
            self.assertEqual(rows[1]["blind_s"], 0.)
            np.testing.assert_allclose(xyz(rows[-1]), (0.002, 0., -0.01), atol=1e-12, rtol=0)

    def test_gap_past_startup_cannot_recover_from_fresh_report(self):
        limit = 1. + 0.16
        late = math.nextafter(limit, math.inf)
        for method in ("fused", "landmark"):
            for middle in ((), (1.125, 1.15625)):
                at = self.run_gap(method, (-1, 1), (*middle, limit), resume=limit)
                self.assertTrue(at[-1]["valid"])
                self.assertAlmostEqual(at[-1]["yaw_rad"], 0.311898812530)
                rows = self.run_gap(method, (-1, 1), (*middle, late), resume=late)
                for row in rows[-2:]:
                    self.assertEqual(row["reason"], "no_motion_prior")
                    self.assertFalse(row["valid"])
                    self.assertEqual(xyz(row), (None, None, None))

    def test_over_limit_prefix_blocks_recovery_even_during_startup(self):
        # The 0.15 s covered part alone already turns through 0.374 rad.
        events = [motor(0.15, -1, 1), dict(motor(1.15625, action="stop_returned"), seq=2)]
        for method in ("fused", "landmark"):
            for middle in ((), (1.125,), (1.15,)):
                times = (1., *middle, 1.15625, 1.21875)
                rows = replay([frame(i, t) for i, t in enumerate(times)], events, method)
                for row in rows[-2:]:
                    self.assertEqual(row["reason"], "flow_timeout")
                    self.assertFalse(row["valid"])
                    self.assertEqual(row["confidence"], 0.)

    def test_reversal_after_wait_still_counts_both_directions(self):
        for method in ("fused", "landmark"):
            for pwm, command, dt in (((-1, 1), (1, -1), 0.08), ((-1, -1), (1, 1), 0.4)):
                for middle in ((1.15625,), (1.125, 1.15625)):
                    end = 1.15625 + dt
                    rows = self.run_gap(method, pwm, middle, command=command, tail=(end, end + 0.05))
                    self.assertAlmostEqual(rows[-2]["blind_s"], end - 1.)
                    for row in rows[-2:]:
                        self.assertEqual(row["reason"], "flow_timeout")
                        self.assertFalse(row["valid"])


class DriveTests(unittest.TestCase):
    def test_matches_released_integrator(self):
        from virtual_track import drive_model
        speed = omega = 0.0
        tracks = (0.0, 0.0)
        side = _DRIVE["map_side_m"]
        for left, right, dt in [(0.3, 0.4, 0.071), (0.9, 0.32, 0.211),
                                (0.4, 0.4, 0.09), (0, 0, 0.12), (-0.3, 0.5, 0.13),
                                (0.4, -0.2, 0.018), (0, 0, 0.11)]:
            ref, tracks = drive_model.integrate(dict(x=0, y=0, yaw=0), tracks,
                                                left, right, dt, _DRIVE)
            step, speed, omega, travel = _integrate(speed, omega, (left, right), dt)
            self.assertGreaterEqual(travel.distance_W + 1e-12, math.hypot(*step[:2]))
            self.assertGreaterEqual(travel.turn_rad + 1e-12, abs(step[2]))
            np.testing.assert_allclose(step, (ref["x"] / side, ref["y"] / side, ref["yaw"]),
                                       rtol=0, atol=1e-11)
            self.assertAlmostEqual(speed, sum(tracks) / (2 * side))
            self.assertAlmostEqual(omega, (tracks[1] - tracks[0]) /
                                   _DRIVE["effective_track_separation_m"])

    def test_return_time_splits_and_same_stamp_order(self):
        events = [motor(0), motor(0.03, -1, 1), motor(0.03, 0.45, 0.45),
                  motor(0.071, action="stop_returned"), motor(0.1, 1, -1)]
        frames = [frame(0), frame(1, 0.1), frame(2, 0.2)]
        frames[0].update(command_pwm=[-1, -1], policy_pwm=[-1, -1], command_sent_mono_s=0)
        events[2]["deadline_mono_s"] = 0.031
        a = replay(frames, events)
        b = replay([frame(0), frame(1, 0.03), frame(2, 0.071), frame(3, 0.1)], events[:-1])
        self.assertEqual(xyz(b[1]), (0, 0, 0))
        self.assertGreater(b[2]["x_W"], 0)
        self.assertGreater(a[1]["x_W"], b[2]["x_W"])
        np.testing.assert_allclose(xyz(a[1]), xyz(b[-1]), atol=1e-12)
        self.assertLess(a[2]["yaw_rad"], a[1]["yaw_rad"])

    def test_stationary_and_braking_without_velocity_reset(self):
        frames = [frame(i) for i in range(17)]
        for row in replay(frames, [motor(0, action="already_stopped")]):
            self.assertEqual(xyz(row), (0, 0, 0))
        for stop in (True, False):
            events = [motor(0, 0.8, 0.8), motor(0.4, action="stop_returned") if stop
                      else motor(0.4, 0.3, 0.3)]
            if stop:
                events.append(motor(0.45, action="already_stopped"))
            dx = np.diff([r["x_W"] for r in replay(frames, events)])
            self.assertGreater(dx[7], dx[8])
            self.assertGreater(dx[8], dx[9])
            self.assertGreater(dx[9], 0)
            if stop:
                self.assertLess(dx[-1], 0.0001)
            else:
                self.assertGreater(dx[-1], 0.001)

    def test_signed_inner_track_and_warmup(self):
        for sign in (-1, 1):
            command = (-0.3, 0.6) if sign > 0 else (0.6, -0.3)
            a, b = replay([frame(0), frame(1)], [motor(-0.15, *command)])
            cold = replay([frame(0), frame(1)], [motor(0, *command)])[1]
            self.assertEqual(xyz(a), (0, 0, 0))
            self.assertGreater(b["x_W"], cold["x_W"])
            self.assertGreater(sign * b["yaw_rad"], 0)
            self.assertLess(b["confidence"], 0.5)

    def test_stale_unknown_and_bad_report(self):
        frames = [frame(i) for i in range(40)]
        rows = replay(frames, [motor(0, 0.4, 0.4), motor(0.99, 1, 1, "requested")])
        self.assertLess(rows[19]["confidence"], rows[2]["confidence"])
        self.assertFalse(rows[21]["valid"])
        self.assertEqual(rows[-1]["reason"], "pwm_timeout")
        for value in (None, float("nan"), 1.1):
            bad = replay(frames, [motor(0, value, 0.1)])
            self.assertFalse(any(r["valid"] for r in bad[1:]))


class EstimatorTests(unittest.TestCase):
    def test_input_contract(self):
        self.assertEqual(replay([]), [])
        with self.assertRaises(ValueError):
            replay([], method="oracle")
        with self.assertRaises(ValueError):
            replay([frame(0), dict(frame(1), session_key="elsewhere")])
        with self.assertRaises(ValueError):
            replay([frame(0)], [dict(motor(0), session_key="other")])
        with self.assertRaises(ValueError):
            replay([frame(0), frame(1)], [motor(0), motor(0.04), motor(0.02)])
        rows = replay([frame(0), frame(1, 0), frame(2, -1), frame(3), frame(4, 1),
                       frame(5, 1.05), dict(frame(6), capture_mono_s=None)], [motor(0)])
        self.assertEqual([r["frame_id"] for r in rows], list(range(7)))
        self.assertEqual([r["valid"] for r in rows], [True, False, False, True, False, False, False])
        for row in rows:
            if not row["valid"]:
                self.assertEqual(xyz(row), (None, None, None))
                self.assertEqual(row["confidence"], 0.0)

    def test_no_future_frame_or_return_payload(self):
        class Future(dict):
            def get(self, key, default=None):
                if key != "mono_s":
                    raise AssertionError("read a future payload")
                return super().get(key, default)

        def source():
            yield frame(0)
            yield frame(1)
            raise AssertionError("unexpected lookahead")

        events = [motor(0, 0.4, 0.4), Future(mono_s=0.08)]
        for method in ("pwm", "flow", "fused", "landmark"):
            rows = estimate_poses(source(), iter(events), method)
            expected = replay([frame(0), frame(1)], events[:1], method)
            self.assertEqual([next(rows), next(rows)], expected)

    def test_flow_only_body_rotation_and_no_motors(self):
        def forbidden():
            raise AssertionError("flow should not consume motors")
            yield

        with patch.object(_estimate, "estimate_pair", side_effect=[pair(0, 0, 0.1), pair(0.005)]):
            rows = replay([frame(0), frame(1), frame(2)], forbidden(), "flow")
        self.assertAlmostEqual(rows[-1]["x_W"], math.cos(0.1) * 0.005)
        self.assertAlmostEqual(rows[-1]["y_W"], math.sin(0.1) * 0.005)

    def test_real_pair_stationary_and_featureless(self):
        textured = np.random.default_rng(1).integers(0, 256, BLANK.shape, dtype=np.uint8)
        good = replay([frame(i, image=textured) for i in range(3)], method="flow")
        np.testing.assert_allclose(xyz(good[-1]), (0, 0, 0), atol=1e-8)
        self.assertFalse(replay([frame(0), frame(1)], method="flow")[-1]["valid"])

    def test_quality_and_disagreement(self):
        def fused(observation):
            with patch.object(_estimate, "estimate_pair", return_value=observation):
                return replay([frame(0), frame(1)], [motor(0)], "fused")[-1]

        good = fused(pair())
        weak = fused(pair(n=8, residual=1.39))
        self.assertLess(weak["confidence"], good["confidence"])
        self.assertLess(weak["x_W"], good["x_W"])
        self.assertLess(fused(pair(0.018, yaw=0.12))["flow_weight"], good["flow_weight"])
        self.assertEqual(fused(pair(1))["source"], "pwm")
        self.assertEqual(fused(pair(float("nan")))["reason"], "implausible_flow")

    def test_missing_images_and_frame_ids(self):
        frames = [frame(0), frame(1), frame(3), frame(4, image=None), frame(5), frame(6)]
        with patch.object(_estimate, "estimate_pair", return_value=pair()) as estimate:
            flow = replay(frames, method="flow")
            self.assertEqual(estimate.call_count, 2)
            fused = replay(frames, [motor(0, 0.4, 0.4)], "fused")
            self.assertEqual(estimate.call_count, 4)
        self.assertEqual([r["valid"] for r in flow], [True, True, False, False, False, True])
        self.assertEqual([r["source"] for r in fused[2:5]], ["pwm"] * 3)
        self.assertLess(fused[3]["confidence"], fused[1]["confidence"])
        lost = replay([frame(0)] + [frame(i, image=None) for i in range(1, 20)] + [frame(20)],
                      [motor(0)], "fused")
        self.assertEqual(lost[-1]["reason"], "image_timeout")

    def test_blind_time_distance_and_yaw_limits(self):
        frames = [frame(i) for i in range(35)]
        for pwm, limit in [((0, 0), 26), ((1, 1), 15), ((-1, 1), 8)]:
            events = [motor(i * 0.05, *pwm) for i in range(35)]
            rows = replay(frames, events, "fused")
            self.assertTrue(rows[1]["valid"])
            self.assertEqual(rows[limit]["reason"], "flow_timeout")
            self.assertFalse(rows[-1]["valid"])
        with patch.object(_estimate, "estimate_pair", side_effect=[pair()] +
                          [dict(valid=False, reason="no_consensus")] * 13 + [pair()] * 20):
            rows = replay(frames, method="flow")
        self.assertFalse(rows[-1]["valid"])
        self.assertEqual(rows[-1]["reason"], "flow_timeout")

    def test_internal_prediction_counts_toward_loss(self):
        frames = [frame(i) for i in range(9)]
        with patch.object(_estimate, "estimate_pair", side_effect=[
            pair(yaw=0.12), *[dict(valid=False, reason="poor_spread")] * 3, pair()
        ]):
            rows = replay(frames, method="flow")
        self.assertEqual(rows[4]["reason"], "flow_timeout")
        self.assertFalse(rows[-1]["valid"])
        missing = [frame(0), frame(1, 0.4, None), frame(2, 0.65)]
        self.assertEqual(replay(missing, [motor(0)])[-1]["reason"], "image_timeout")

    def test_drift_bound_even_with_continuous_support(self):
        frames = [frame(i) for i in range(1400)]
        with patch.object(_estimate, "estimate_pair", return_value=pair(yaw=0.12)):
            rows = replay(frames, method="flow")
        self.assertGreater(rows[1]["confidence"], rows[900]["confidence"])
        self.assertEqual(rows[-1]["reason"], "drift_limit")


def red_patch(top=80):
    image = BLANK.copy()
    image[top:210, 38:101, 2] = 185
    image[top:210, 122:185, 2] = 185
    return image


class LandmarkTests(unittest.TestCase):
    def test_label_alone_and_clipped_edge_are_insufficient(self):
        self.assertIsNone(_edge(BLANK, "red"))
        self.assertIsNone(_edge(red_patch(), "blue"))
        self.assertIsNone(_edge(red_patch(0), "red"))
        self.assertIsNotNone(_edge(red_patch(), "red"))

    def test_causal_loop_correction_only_once(self):
        # Complete a synthetic circle using mocked body increments. The same
        # image alone during an uninterrupted visit cannot close a loop.
        image = red_patch()
        frames = [frame(i, image=image, color="red" if i < 5 or i >= 149 else None)
                  for i in range(157)]
        steps = [pair()] * 4 + [pair(yaw=2 * math.pi / 144)] * 144 + [pair()] * 8
        with patch.object(_estimate, "estimate_pair", side_effect=steps):
            corrected = replay(frames, method="landmark")
        with patch.object(_estimate, "estimate_pair", side_effect=steps):
            fused = replay(frames, method="fused")
        updates = [p for p in corrected if p["source"] == "landmark"]
        self.assertEqual(len(updates), 1)
        info = updates[0]["landmark"]
        self.assertEqual(info["anchor_frame"], 3)
        self.assertEqual(info["support_frames"], [149, 150, 151])
        for a, b in zip(corrected[:151], fused[:151]):
            self.assertEqual(xyz(a), xyz(b))
        self.assertLess(corrected[151]["x_W"], fused[151]["x_W"])
        self.assertLessEqual(math.hypot(*info["correction"][:2]), 0.030001)
        self.assertLessEqual(abs(info["correction"][2]), 0.08)

    def test_other_sites_direction_geometry_and_ambiguity(self):
        def visit(book, start, pose, image, dx=0.003):
            for i in range(start, start + 3):
                _, evidence = book.observe(frame(i, image=image, color="red"), pose,
                                           (dx, 0, 0), True)
            return evidence["decision"]

        image = red_patch()
        origin = (0, 0, 0)
        book = Landmarks()
        self.assertEqual(visit(book, 1, origin, image), "new_anchor")
        self.assertEqual(visit(book, 50, origin, image), "too_recent")
        book.travel += 0.5
        self.assertEqual(visit(book, 100, (0.45, 0, 0), image), "new_anchor")
        self.assertEqual(len(book.anchors), 2)
        self.assertEqual(visit(book, 150, (0.48, 0, math.pi), image), "incompatible")
        self.assertEqual(visit(book, 200, origin, red_patch(130)), "incompatible")
        self.assertEqual(visit(book, 250, origin, image, -0.003), "weak_or_not_forward")
        self.assertEqual(visit(book, 300, origin, image), "corrected")
        self.assertEqual(visit(book, 350, origin, image), "too_recent")
        book.anchors.append(book.anchors[0])
        self.assertEqual(visit(book, 400, origin, image), "ambiguous")
