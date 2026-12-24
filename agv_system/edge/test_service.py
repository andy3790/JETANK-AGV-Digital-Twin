"""No model, camera, transport, hardware API or wall-clock sleeps required."""

from dataclasses import replace
from queue import Full, SimpleQueue
from threading import Event
import unittest

import numpy as np

from agv_system.control import (
    ChecksPassed, Disconnected, Fault, Message, Observation, State, StopReply, ViewFrame,
)
from agv_system.edge import DriveService, Frame, FrameFeed, MotorDouble, Steering
from agv_system.edge.demo import Scenario, synthetic, violations
from agv_system.edge.motor import Command, Output, ZERO


IMAGE = np.zeros((224, 224, 3), np.uint8)


def stop(op="STOP"):
    return Message("cmd/stop", dict(op=op, command_id="cancel", reason="TEST"))


class ServiceTests(unittest.TestCase):
    def scenario(self, *args, **options):
        sim = Scenario(*args, **options)

        def cleanup():
            sim.service.close()
            self.assertEqual(sim.motor.pwm, ZERO)
            self.assertEqual(violations(sim.history()), 0)
        self.addCleanup(cleanup)
        return sim

    def moving(self, **options):
        s = self.scenario(**options)
        s.auto()
        for i in (1, 2, 3):
            s.frame(80 + i * 20, i)
        self.assertTrue(any(s.motor.pwm))
        return s

    def manual(self):
        s = self.scenario()
        s.mode(60, "MANUAL")
        s.step(70)
        s.frame(100, 1)
        s.step(101, s.manual(1, 1))
        self.assertTrue(s.status.manual_armed)
        s.frame(150, 2)
        s.step(151, s.manual(2, 2, 1., .5, True))
        self.assertEqual(s.motor.pwm, (.065, .13))
        return s

    def test_pad_requires_opt_in_and_new_neutral_on_direction_change(self):
        for direction, signs in (("back",(-1,-1)), ("left",(-1,1)), ("right",(1,-1)),
                                 ("forward",(1,1)), (None,(0,0))):
            s = self.scenario(ceiling=1., mock_pad=bool(direction))
            s.mode(60, "MANUAL")
            s.step(70)
            s.frame(100, 1)
            s.step(101, s.manual(1, 1))
            def pressed(n, name):
                msg = s.manual(n, n, .75, 0., True)
                return Message("cmd/manual", dict(msg.payload, mock_motion=name))
            for n in (2,3):
                s.frame(50+50*n, n)
                s.step(51+50*n, pressed(n, direction or "back"))
                self.assertEqual(s.motor.pwm, tuple(.13*(n-1)*v for v in signs))
            s.frame(250, 4)
            s.step(251, pressed(4, "forward" if direction=="back" else "back"))
            self.assertEqual(s.motor.pwm, ZERO)

    def test_mock_neutral_round_trip_does_not_extend_press_or_motion(self):
        s = self.scenario(mock_pad=True)
        s.mode(60, "MANUAL")
        s.step(70)
        s.frame(100, 1)
        s.frame(169, 2)
        s.step(170, s.manual(1, 2))
        s.frame(230, 3)
        s.step(275)
        self.assertTrue(s.status.manual_armed)
        self.assertEqual(s.motor.pwm, ZERO)
        s.frame(280, 4)
        s.step(281, s.manual(2, 4, .4, 0., True))
        self.assertTrue(any(s.motor.pwm))
        self.assertEqual(s.service.result.permit.expires_ms, 430)
        s.step(430)
        self.assertEqual(s.motor.pwm, ZERO)

    def test_ready_and_one_three_frame_window(self):
        def intermittent(frame, speed, clock):
            if frame.frame_id == 4:
                return Steering(False, None, "no_path")
            return synthetic(frame, speed, clock)
        s = self.scenario(lambda: intermittent)
        s.mode(60, "AUTO")
        s.step(70)
        s.frame(75, 1)
        self.assertEqual(s.status.state, State.AUTO_READY)
        s.start_auto(speed=.26)
        for i in range(2, 7):
            s.frame(80 + i * 20, i)
            self.assertEqual(s.status.state, State.AUTO_ACQUIRE)
            self.assertEqual(s.motor.pwm, ZERO)
        s.frame(220, 7)
        self.assertEqual(s.status.state, State.AUTO_ACTIVE)
        self.assertEqual(s.motor.pwm, (.13, .26))
        self.assertFalse(s.step(225, s.echo()).outputs)

    def test_cold_start_requires_three_timely_frames_and_keeps_live_deadline(self):
        s = self.scenario(fresh_start=True)
        s.auto()
        s.frame(90, 1, sent=205)
        s.frame(210, 2, sent=250)
        s.frame(260, 3, sent=300)
        s.frame(312, 4, capture=281)
        self.assertEqual(s.status.state, State.AUTO_ACQUIRE)
        self.assertEqual(s.motor.pwm, ZERO)
        s.frame(340, 5, sent=390)
        self.assertEqual(s.status.state, State.AUTO_ACTIVE)
        self.assertTrue(any(s.motor.pwm))
        s.frames.offer(Frame(s.boot, 6, 510, IMAGE))
        s.step(510, s.echo())
        self.assertTrue(any(s.motor.pwm))
        s.step(540)
        self.assertEqual(s.motor.pwm, ZERO)

    def test_late_old_mission_in_new_auto_epoch(self):
        entered, release = Event(), Event()
        histories = []

        def factory():
            frames = []
            histories.append(frames)

            def infer(frame, speed, clock):
                frames.append(frame.frame_id)
                if frame.frame_id == 4:
                    entered.set()
                    release.wait(5)
                return synthetic(frame, speed, clock)
            return infer

        s = self.moving(factory=factory)
        self.addCleanup(release.set)
        old = s.service.result
        s.frames.offer(Frame(s.boot, 4, 150, IMAGE))
        s.step(150)
        self.assertTrue(entered.wait(2))
        s.mode(151, "MANUAL")
        self.assertEqual(s.motor.pwm, ZERO)
        s.step(152)
        self.assertEqual(s.status.state, State.MANUAL_READY)
        s.mode(153, "AUTO")
        s.step(154)
        s.start_auto(155, "new")
        release.set()
        s.service.wait_inference()
        self.assertEqual(s.step(160).discarded_frame, 4)
        for i in range(5, 8):
            s.frame(120 + 10 * i, i)
            self.assertEqual(any(s.motor.pwm), i == 7)
        self.assertEqual(histories, [[1, 2, 3, 4], [5, 6, 7]])
        self.assertNotEqual(s.status.drive_epoch, old.status.drive_epoch)
        self.assertEqual(s.service.result.permit.mission_id, "new")

    def test_simultaneous_stop_and_inference(self):
        s = self.moving()
        s.frames.offer(Frame(s.boot, 4, 155, IMAGE))
        s.step(155)
        s.service.wait_inference()
        cycle = s.step(160, stop("LOCK_STOP"), Disconnected("C"))
        self.assertEqual(cycle.outputs[0].reason, "stop")
        self.assertIsNotNone(cycle.result.lock_write)
        self.assertIsNone(cycle.result.permit)
        self.assertEqual(s.motor.pwm, ZERO)

    def test_expiry_even_without_fsm_step_and_frozen_camera(self):
        s = self.moving()
        p = s.service.result.permit
        self.assertEqual(p.expires_ms, 320)
        s.now = 319
        self.assertTrue(any(s.motor.pwm))
        s.now = 320
        self.assertEqual(s.motor.pwm, ZERO)
        c = s.step(340, s.echo())
        self.assertEqual(c.outputs[0].reason, "lease_expired")
        self.assertIn("CAMERA_STALL", [r.reason for r in c.result.records])
        s.step(341)
        self.assertEqual(s.status.state, State.FAULT)

    def test_camera_deadline_shorter_than_motor_lease(self):
        s = self.scenario()
        s.auto()
        for i in (1, 2, 3):
            s.frame(80 + i * 50, i, capture=80 + i * 25)
        self.assertEqual(s.service.result.permit.expires_ms, 355)
        self.assertFalse(s.step(300, s.echo()).outputs)
        self.assertTrue(any(s.motor.pwm))
        s.now = 355
        self.assertEqual(s.motor.pwm, ZERO)

    def test_inference_stall_with_new_frames(self):
        release = Event()
        def slow(frame, speed, clock):
            if frame.frame_id == 4:
                release.wait(5)
            return synthetic(frame, speed, clock)
        s = self.moving(factory=lambda: slow)
        self.addCleanup(release.set)
        for i, t in enumerate((150, 210, 270, 350), 4):
            s.frames.offer(Frame(s.boot, i, t, IMAGE))
            c = s.step(t)
        self.assertEqual(s.motor.pwm, ZERO)
        self.assertIn("INFERENCE_STALL", [r.reason for r in c.result.records])
        release.set()
        s.service.wait_inference()
        self.assertEqual(s.step(351).discarded_frame, 4)
        self.assertEqual(s.status.state, State.FAULT)

    def test_missing_ack_wrong_id_unverified_and_at_deadline(self):
        s = self.moving()
        s.motor.auto_reply = False
        req = s.mode(150, "MANUAL").result.stop
        self.assertEqual(s.motor.pwm, ZERO)
        s.motor.reply(StopReply("demo:stop:1", "stop_returned"))
        self.assertIn("STALE_STOP", s.step(151).result.drops)
        s.motor.reply(StopReply(req.stop_id, "already_stopped"))
        self.assertIn("UNVERIFIED_STOP", s.step(152).result.drops)
        self.assertEqual(s.step(449).result.stop, req)
        s.motor.reply(StopReply(req.stop_id, "stop_returned"))
        s.step(req.deadline_ms)
        self.assertEqual(s.status.state, State.FAULT)
        self.assertEqual(s.status.motor_output, "UNKNOWN")
        self.assertEqual(s.status.physical_stop, "UNKNOWN")

    def test_failed_ack_and_stop_during_mode_change(self):
        for fail in (False, True):
            s = self.moving()
            s.motor.auto_reply = False
            req = s.mode(150, "MANUAL").result.stop
            s.step(151, stop())
            s.motor.reply(StopReply(req.stop_id, "failed" if fail else "already_stopped", True))
            s.step(152)
            self.assertEqual(s.status.state, State.FAULT if fail else State.STANDBY)

    def test_manual_sign_ramp_zero_release_and_old_command(self):
        s = self.manual()
        s.frame(200, 3)
        old = s.manual(3, 3, 1., -1., True)
        s.step(201, old)
        self.assertEqual(s.motor.pwm, (.26, 0.))
        s.step(202, s.manual(4, 3, 0., -1., True))
        self.assertEqual(s.motor.pwm, ZERO)
        s.step(203, s.manual(5, 3))
        self.assertEqual(s.status.state, State.STOPPING)
        s.step(204)
        s.mode(205, "AUTO")
        s.step(206)
        self.assertIn("STALE_CONTEXT", s.step(207, old).result.drops)
        self.assertEqual(s.status.state, State.AUTO_READY)
        self.assertEqual(s.motor.pwm, ZERO)

    def renewal(self, manual, offset, *, watchdog=False, auto_reply=True):
        """Controller sees the replacement 1 ms before the old deadline."""
        s = self.manual() if manual else self.moving()
        s.motor.auto_reply = auto_reply
        deadline = 300 if manual else 320
        self.assertEqual(s.service.result.permit.expires_ms, deadline)
        if manual:
            s.frame(250, 3)
            events = (s.manual(3, 3, 1., .5, True),)
        else:
            s.frames.offer(Frame(s.boot, 4, 310, IMAGE))
            s.step(310)
            s.service.wait_inference()
            events = ()
        old_clock, motor_clock = s.service._clock, s.motor._clock
        arrival = deadline + offset
        if watchdog:
            s.motor._start_timer()

            def between_poll_and_write():
                s.service._clock = old_clock
                with s.motor._cv:
                    s.now = arrival
                    s.motor._cv.notify_all()
                    self.assertTrue(s.motor._cv.wait_for(lambda: s.motor._pwm == ZERO, 2))
                return deadline - 1
            s.service._clock = between_poll_and_write
        else:
            reads = iter((deadline - 1, arrival))
            s.motor._clock = lambda: next(reads, arrival)
        try:
            c = s.step(deadline - 1, *events)
        finally:
            s.now = arrival
            s.service._clock, s.motor._clock = old_clock, motor_clock
        return s, c

    def test_receipt_before_at_and_after_lease(self):
        for manual in (True, False):
            for offset in (-1, 0, 1):
                with self.subTest(manual=manual, offset=offset):
                    s, c = self.renewal(manual, offset)
                    self.assertEqual(any(s.motor.pwm), offset < 0, c.outputs)
                    if offset < 0:
                        self.assertEqual([w.reason for w in c.outputs], ["apply"])
                        continue
                    self.assertEqual(c.outputs[0].reason, "lease_expired")
                    self.assertFalse(any(any(w.pwm) for w in c.outputs))
                    self.assertIsNone(c.result.permit)
                    self.assertIsNotNone(c.result.stop)
                    self.assertIn("MOTOR_LEASE_EXPIRED", [r.reason for r in c.result.records])

    def test_watchdog_expiry_between_poll_and_write(self):
        for manual in (True, False):
            with self.subTest(manual=manual):
                s, c = self.renewal(manual, 1, watchdog=True)
                self.assertEqual(s.motor.pwm, ZERO, c.outputs)
                self.assertEqual(c.outputs[0].reason, "lease_expired")
                self.assertIsNotNone(c.result.stop)

    def test_mock_lease_recheck_needs_verified_stop_new_frame_and_explicit_reset(self):
        from agv_system.jetson.bridge import LeaseCheck
        for manual in (True, False):
            s, c = self.renewal(manual, 1)
            guard = LeaseCheck()
            guard.observe(c)
            now = s.now + 5
            new = ViewFrame("demo", 11, now + 5)
            self.assertFalse(guard.ready(new))
            guard.observe(s.step(now, s.echo()))
            self.assertEqual(s.status.state, State.FAULT)
            self.assertFalse(guard.ready(ViewFrame("demo", 10, now)))
            self.assertTrue(guard.ready(new))
            s.frames.offer(Frame(s.boot, 11, now + 5, IMAGE))
            s.step(now + 6, ChecksPassed())
            self.assertEqual(s.status.state, State.FAULT)
            self.assertEqual(s.motor.pwm, ZERO)
            s.control(now + 7, "RESET")
            self.assertEqual(s.status.state, State.STANDBY)
            self.assertEqual(s.motor.pwm, ZERO)

    def test_lease_then_link_loss_requires_new_zero_and_camera_sample(self):
        from agv_system.jetson.bridge import LeaseCheck
        s, c = self.renewal(True, 1)
        guard = LeaseCheck()
        guard.observe(c)
        guard.observe(s.step(310))
        old = ViewFrame("demo", 10, 320)
        self.assertTrue(guard.ready(old))
        guard.observe(s.step(330, Disconnected("C")))
        self.assertFalse(guard.ready(old))
        guard.observe(s.step(340))
        self.assertEqual(s.status.inhibits, ("FAULT", "LINK_LOST"))
        self.assertFalse(guard.ready(old))
        self.assertTrue(guard.ready(ViewFrame("demo", 11, 350)))
        self.assertEqual(s.motor.pwm, ZERO)

    def test_lease_check_does_not_clear_other_faults(self):
        from agv_system.jetson.bridge import LeaseCheck
        s, c = self.renewal(True, 1)
        guard = LeaseCheck()
        guard.observe(c)
        guard.observe(s.step(310))
        guard.observe(s.step(320, Fault("MOTOR_REJECTED")))
        guard.observe(s.step(330))
        self.assertFalse(guard.ready(ViewFrame("demo", 10, 340)))

    def test_late_renewal_stop_reply_missing_or_stale(self):
        s, c = self.renewal(True, 1, auto_reply=False)
        req = c.result.stop
        self.assertEqual(s.status.state, State.STOPPING)
        s.motor.reply(StopReply("demo:stop:1", "stop_returned"))
        self.assertIn("STALE_STOP", s.step(310, s.echo()).result.drops)
        self.assertEqual(s.step(311).result.stop, req)
        s.motor.reply(StopReply(req.stop_id, "stop_returned"))
        s.step(req.deadline_ms)
        self.assertEqual(s.status.state, State.FAULT)
        self.assertEqual(s.status.motor_output, "UNKNOWN")
        s.step(req.deadline_ms + 1, ChecksPassed())
        result = s.control(req.deadline_ms + 2, "RESET").result
        self.assertEqual(result.acks[0].reason, "STOP_UNCONFIRMED")
        self.assertEqual(s.motor.pwm, ZERO)

    def test_motor_keeps_expiry_across_reads_and_newer_permits(self):
        s = self.manual()
        permit = s.service.result.permit
        s.now = permit.expires_ms
        self.assertEqual(s.motor.pwm, ZERO)
        # Even draining expiry evidence must not re-enable this endpoint.
        self.assertEqual(s.motor._drain()[0].reason, "lease_expired")
        for seq in (3, 4):
            p = replace(permit, seq=seq, issued_ms=300, expires_ms=400)
            result = replace(s.service.result, permit=p, status=replace(s.status, last_manual_seq=seq))
            fault = s.motor._sync(result, Command(p, (.1, .2)))
            self.assertEqual(fault, Fault("MOTOR_LEASE_EXPIRED"))
            self.assertEqual(s.motor.pwm, ZERO)

    def test_lease_violation_audit_same_and_later_cycle(self):
        for manual in (True, False):
            with self.subTest(manual=manual):
                _, c = self.renewal(manual, -1)
                w, = c.outputs
                self.assertEqual(violations([c]), 0)
                expired = Output(w.ms, "lease_expired", ZERO, w.epoch)
                self.assertEqual(violations([replace(c, outputs=(expired, w))]), 1)
                self.assertEqual(violations([replace(c, outputs=(expired,)), c]), 1)
                prior = replace(expired, epoch=w.epoch - 1)
                self.assertEqual(violations([replace(c, outputs=(prior,)), c]), 0)

    def test_late_renewal_needs_new_manual_press_or_new_mission(self):
        for manual in (True, False):
            with self.subTest(manual=manual):
                s, c = self.renewal(manual, 1)
                self.assertIsNotNone(c.result.stop)
                s.step(325)
                self.assertEqual(s.status.state, State.FAULT)
                self.assertEqual(s.status.motor_output, "ZERO_CONFIRMED")
                self.assertIsNone(s.status.mission_id)
                s.step(330, s.echo(), ChecksPassed())
                s.control(335, "RESET")
                s.mode(340, "MANUAL" if manual else "AUTO")
                s.step(345)
                self.assertGreater(s.status.drive_epoch, c.result.stop.drive_epoch)
                if manual:
                    s.frame(400, 5)
                    self.assertIn("NOT_ARMED", s.step(401, s.manual(1, 5, 1., 0., True)).result.drops)
                    self.assertEqual(s.motor.pwm, ZERO)
                    s.frame(450, 6)
                    s.step(451, s.manual(2, 6))
                    self.assertEqual(s.motor.pwm, ZERO)
                    s.frame(500, 7)
                    s.step(501, s.manual(3, 7, 1., 0., True))
                else:
                    self.assertEqual(s.start_auto(350).result.acks[0].reason, "ID_CONFLICT")
                    s.start_auto(360, "new")
                    for i in range(5, 8):
                        s.frame(300 + i * 20, i)
                        self.assertEqual(any(s.motor.pwm), i == 7)
                    self.assertEqual(s.status.mission_id, "new")
                self.assertTrue(any(s.motor.pwm))

    def start_pair(self):
        s = self.scenario()
        s.mode(60, "AUTO")
        s.step(70)
        body = dict(**s.link(), command_id="start", op="START_AUTO",
                    expected_rev=s.status.state_rev, run_id="R", mission_id="M",
                    task="FOLLOW_LINE", loss_policy="STOP", max_pwm=.4)
        return s, Message("cmd/control", body)

    def test_start_uses_accepted_body_only(self):
        for missing in (False, True):
            for bad_first in (False, True):
                with self.subTest(missing=missing, bad_first=bad_first):
                    s, good = self.start_pair()
                    data = dict(good.payload, max_pwm=.1)
                    if missing:
                        del data["max_pwm"]
                    else:
                        data["extra"] = True
                    bad = Message("cmd/control", data)
                    pair = (bad, good) if bad_first else (good, bad)
                    c = s.step(80, *pair)
                    self.assertEqual([a.result for a in c.result.acks],
                                     ["REJECTED", "ACCEPTED"] if bad_first else ["ACCEPTED", "REJECTED"])
                    for i in (1, 2, 3):
                        c = s.frame(80 + 20 * i, i)
                        self.assertEqual(c.steering.pwm, (.2, .4))
                    self.assertEqual(s.motor.pwm, (.2, .4))

    def test_duplicate_and_conflicting_start_bodies(self):
        s, good = self.start_pair()
        different = replace(good, payload=dict(good.payload, max_pwm=.1))
        c = s.step(80, replace(different, retained=True), good, different, good)
        self.assertEqual([a.result for a in c.result.acks], ["ACCEPTED", "REJECTED", "ACCEPTED"])
        self.assertEqual(c.result.acks[1].reason, "ID_CONFLICT")
        for i in (1, 2, 3):
            s.frame(80 + 20 * i, i)
        self.assertEqual(s.motor.pwm, (.2, .4))

    def test_unmatched_ack_aborts_start_before_inference(self):
        s, good = self.start_pair()
        # An invalid stop contributes an extra ACK for this ID. There is no
        # one-to-one control body mapping, so do not guess at the authority.
        extra = Message("cmd/stop", dict(command_id="start", op="bad"))
        c = s.step(80, good, extra)
        self.assertEqual([a.result for a in c.result.acks], ["REJECTED", "ACCEPTED", "ABORTED"])
        self.assertEqual(c.result.acks[-1].reason, "AMBIGUOUS_START_AUTO")
        self.assertIsNotNone(c.result.stop)
        self.assertIsNone(c.result.permit)
        for i in (1, 2, 3):
            c = s.frame(80 + 20 * i, i)
            self.assertIsNone(c.steering)
            self.assertEqual(s.motor.pwm, ZERO)
        self.assertEqual(s.status.state, State.FAULT)

    def test_blocked_inference_has_its_own_frame(self):
        for overlap in (False, True):
            with self.subTest(overlap=overlap):
                s = self.moving()
                s.step(320)
                s.step(321)
                self.assertEqual(s.status.state, State.BLOCKED)
                s.frames.offer(Frame(s.boot, 5, 330, IMAGE))
                s.step(330)
                s.service.wait_inference()
                if overlap:
                    s.frames.offer(Frame(s.boot, 6, 340, IMAGE))
                c = s.step(340)
                self.assertEqual(c.view, ViewFrame(s.boot, 6, 340) if overlap else None)
                self.assertTrue(c.steering.path_ok)
                self.assertEqual(c.inference_frame, ViewFrame(s.boot, 5, 330))
                self.assertIsNone(c.observation)
                self.assertIsNone(c.result.permit)
                self.assertEqual(s.status.state, State.BLOCKED)
                self.assertEqual(s.motor.pwm, ZERO)

    def test_manual_expiry_echo_cannot_refresh_and_held_button(self):
        s = self.manual()
        old = s.manual(3, 2, 1., .5, True)
        s.step(250, s.echo())
        self.assertTrue(any(s.motor.pwm))
        s.step(300, old)
        self.assertEqual(s.motor.pwm, ZERO)
        s.step(301)
        s.frame(350, 3)
        self.assertIn("NOT_ARMED", s.step(351, s.manual(1, 3, .5, 0., True)).result.drops)

    def test_manual_display_freeze_with_live_camera(self):
        s = self.manual()
        for i in range(3, 7):
            t = 50 + 50 * i
            s.frame(t, i)
            s.step(t + 1, s.manual(i, 1, 1., 0., True))
        self.assertEqual(s.service.result.permit.expires_ms, 400)
        s.frame(400, 7)
        self.assertEqual(s.motor.pwm, ZERO)
        self.assertFalse(s.status.manual_armed)

    def test_path_lost_no_internal_restart(self):
        def lose(frame, speed, clock):
            if frame.frame_id == 4:
                return Steering(False, None, "lost")
            return synthetic(frame, speed, clock)
        s = self.moving(factory=lambda: lose)
        s.frame(160, 4)
        self.assertEqual(s.motor.pwm, ZERO)
        s.step(161)
        for i in range(5, 9):
            c = s.frame(100 + i * 20, i)
            self.assertIsNotNone(c.steering)
            self.assertIsNone(c.result.permit)
            self.assertEqual(s.status.state, State.BLOCKED)

    def test_immutable_subscribers_pts_and_capture_validation(self):
        s = self.scenario()
        a, b = s.service.subscribe(), s.service.subscribe()
        buf = IMAGE.copy()
        s.frame(60, 1, buf, pts=1)
        buf[:] = 255
        first = a.poll()
        self.assertEqual(int(first.bgr.max()), 0)
        with self.assertRaises(ValueError):
            first.bgr.flags.writeable = True
        self.assertIsNone(a.poll())
        for i in (2, 3, 4):
            s.frame(60 + i, i, pts=i)
        self.assertIs(a.poll(), b.poll())
        s.frame(70, 5, pts=4)
        self.assertEqual(s.status.state, State.FAULT)
        self.assertIsNone(b.poll())
        with self.assertRaises(ValueError):
            Frame(s.boot, 6, 80, np.zeros((224, 224), np.float32))

    def test_reject_external_observations_and_second_owner(self):
        s = self.scenario()
        for event in (Observation(s.boot, "R", "M", 2, 3, 100, True),
                      StopReply("a", "stop_returned"), ViewFrame("other", 4, 60)):
            with self.assertRaises(TypeError):
                s.service.step(event)
        for frames, motor in ((s.frames, MotorDouble()), (FrameFeed(), s.motor)):
            with self.assertRaises(RuntimeError):
                DriveService("second", clock=lambda: 0, motor=motor, frames=frames,
                             records=SimpleQueue(), policy_factory=lambda: synthetic)

    def test_boot_lock_zero_and_disabled_ceiling(self):
        for locked, ok in ((True, True), (None, True), (False, False)):
            motor = MotorDouble(startup_ok=ok)
            with DriveService("B", frames=FrameFeed(), motor=motor, clock=lambda: 0,
                              records=SimpleQueue(), policy_factory=lambda: synthetic) as svc:
                svc.start(locked=locked, checks_ok=True)
                svc.step()
                self.assertEqual(svc.result.status.state, State.STOP_LOCKED if locked else State.FAULT)
                self.assertEqual(motor.pwm, ZERO)
        s = self.scenario(ceiling=None)
        self.assertEqual(s.mode(60, "AUTO").result.acks[0].reason, "UNSUPPORTED_CAPABILITY")

    def test_independent_envelope_and_stale_command_at_motor_boundary(self):
        s = self.moving()
        r = s.service.result
        for pwm, accept in [((-.18, .4), True), ((-.180001, .4), False),
                            ((-.1, .2), False), ((.4, .41), False),
                            ((float("nan"), .3), False), ((-.01, -.01), False)]:
            motor = MotorDouble()
            motor._claim(s.boot, lambda: 140, .4)
            motor._sync(r, Command(r.permit, pwm, 140))
            self.assertEqual(motor.pwm, pwm if accept else ZERO)
            motor._close()
        for field in (dict(boot_id="other"), dict(run_id="old"), dict(mission_id="old"),
                      dict(drive_epoch=1), dict(frame_id=1), dict(expires_ms=9999)):
            motor = MotorDouble()
            motor._claim(s.boot, lambda: 140, .4)
            motor._sync(r, Command(replace(r.permit, **field), (.2, .4), 140))
            self.assertEqual(motor.pwm, ZERO)
        motor = MotorDouble()
        motor._claim(s.boot, lambda: r.permit.expires_ms, .4)
        motor._sync(r, Command(r.permit, (.2, .4), 140))
        self.assertEqual(motor.pwm, ZERO)

    def test_record_failure_cannot_delay_stop(self):
        s = self.moving()
        writes = []
        class FullStore:
            def put_nowait(self, cycle):
                writes.append(s.motor.pwm)
                raise Full
        s.service._records = FullStore()
        with self.assertRaises(Full):
            s.step(150, stop("LOCK_STOP"))
        self.assertEqual(writes, [ZERO])
        self.assertIsNotNone(s.service.unsaved.result.lock_write)

    def test_entire_old_batch_cannot_roll_back_motor_epoch(self):
        s = self.moving()
        old = s.service.result
        command = Command(old.permit, (.2, .4), 140)
        s.mode(160, "MANUAL")
        s.step(161)
        s.motor._sync(old, command)
        self.assertEqual(s.motor.pwm, ZERO)
        self.assertNotEqual(s.status.drive_epoch, old.status.drive_epoch)

    def test_slow_output_boundary_never_writes_expired_permit(self):
        s = self.moving()
        s.frames.offer(Frame(s.boot, 4, 160, IMAGE))
        s.step(160)
        s.service.wait_inference()
        # Only the motor's independent receipt clock advances.
        receipt = iter((160, 360))
        s.motor._clock = lambda: next(receipt, 360)
        c = s.step(160)
        self.assertEqual([w.reason for w in c.outputs], ["lease_expired", "rejected"])
        self.assertTrue(all(w.pwm == ZERO for w in c.outputs))
        self.assertEqual(s.motor.pwm, ZERO)
        s.step(360)
        s.step(361)
        self.assertEqual(s.status.state, State.FAULT)

    def test_duplicate_future_old_boot_and_stale_camera(self):
        for boot, number, capture in (("demo", 3, 150), ("demo", 4, 140),
                                      ("demo", 4, 161), ("old", 4, 150), ("demo", 4, 100)):
            s = self.moving()
            s.frames.offer(Frame(boot, number, capture, IMAGE))
            c = s.step(160)
            self.assertIn("INVALID_CAMERA_FRAME", [r.reason for r in c.result.records])
            self.assertEqual(s.motor.pwm, ZERO)

    def test_service_exit_consumes_zero_reply_and_does_not_repeat_events(self):
        s = self.moving()
        s.service.close()
        self.assertIsNone(s.service.result.permit)
        self.assertEqual(s.status.state, State.STANDBY)
        self.assertEqual(s.status.motor_output, "ZERO_CONFIRMED")
        ids = [r.event_id for c in s.history() for r in c.result.records]
        self.assertEqual(len(ids), len(set(ids)))

    def test_watchdog_independent_of_control_loop(self):
        s = self.moving()
        done = Event()

        def pause():
            # No service tick or pwm property read can expire the output here.
            with s.motor._cv:
                s.now = 320
                self.assertTrue(s.motor._cv.wait_for(lambda: s.motor._pwm == ZERO, timeout=2))
            done.set()
            return ()
        s.service.run(pause, done)
        self.assertEqual(s.motor.pwm, ZERO)

    def test_loop_idle_and_finally_zero(self):
        s = self.moving()
        done = Event()
        def receive():
            done.set()
            return [Fault("camera")]
        s.service.run(receive, done)
        self.assertEqual(s.motor.pwm, ZERO)
        with self.assertRaises(RuntimeError):
            s.step(200)


if __name__ == "__main__":
    unittest.main()
