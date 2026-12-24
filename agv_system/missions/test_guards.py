"""Regression cases for START_AUTO routing, stop deadlines and signed PWM."""

from dataclasses import replace
import unittest

from agv_system.control import Fault, Obstacle, State, StopReply
from agv_system.edge.demo import violations
from agv_system.missions.test_runner import Run, cancel


class GuardTests(unittest.TestCase):
    def setup_run(self):
        run = Run()

        def close():
            run.runner.close()
            cycles = []
            while not run.records.empty():
                cycles.append(run.records.get_nowait())
            self.assertEqual(violations(cycles), 0)
            self.assertFalse(any(run.motor.pwm))

        self.addCleanup(close)
        return run

    def moving(self):
        r = self.setup_run()
        r.begin()
        for i in range(4):
            r.frame(i)
        self.assertEqual(r.runner.status.state, State.AUTO_ACTIVE)
        self.assertEqual(r.motor.pwm, (.4, .4))
        return r

    def assert_stopping(self, r, step):
        self.assertEqual(r.runner.status.state, State.STOPPING)
        self.assertIsNone(step.event)
        self.assertIsNone(step.cycles[-1].result.permit)
        self.assertEqual(r.motor.pwm, (0., 0.))
        self.assertFalse(any(any(w.pwm) for c in step.cycles for w in c.outputs))
        self.assertEqual([w.reason for c in step.cycles for w in c.outputs].count("stop"), 1)

    def assert_terminal_once(self, r, step, kind, reason):
        event = step.event
        self.assertIsNotNone(event)
        self.assertEqual((event.type, event.reason), (kind, reason))
        self.assertEqual(event.plan, r.plan)
        self.assertEqual(event.zero_confirmed, reason != "STOP_UNCONFIRMED")
        self.assertEqual(r.motor.pwm, (0., 0.))
        r.motor.reply(StopReply(event.stop_request_id, "stop_returned"))
        duplicate = r.step(r.now+1)
        self.assertIn("STALE_STOP", duplicate.cycles[0].result.drops)
        self.assertIsNone(duplicate.event)
        self.assertIsNone(r.frame().event)
        self.assertFalse(any(r.motor.pwm))


class StartGuardTests(GuardTests):
    def test_malformed_start_revokes_live_permit_immediately(self):
        for reason in ("BAD_PAYLOAD", "OUT_OF_RANGE"):
            with self.subTest(reason=reason):
                r = self.moving()
                msg = r.command()
                if reason == "BAD_PAYLOAD":
                    del msg.payload["mission_id"]
                else:
                    msg.payload["max_pwm"] = 2.
                step = r.step(r.now+1, msg)
                self.assert_stopping(r, step)
                self.assertEqual(step.rejection, reason)
                result = step.cycles[0].result
                self.assertEqual([(a.result, a.reason) for a in result.acks
                                  if a.command_id == msg.payload["command_id"]], [("REJECTED", reason)])
                self.assertIn("INVALID_EDGE_INPUT", [rec.reason for rec in result.records])
                self.assert_terminal_once(r, r.step(r.now+1), "CANCELLED", "INVALID_EDGE_INPUT")

    def test_valid_busy_distinct_from_original_start_retry(self):
        r = self.setup_run()
        msg = r.command()
        start = r.step(88, msg, request=r.plan, fix=r.fix)
        accepted = start.cycles[0].result.acks[0]
        self.assertEqual(accepted.result, "ACCEPTED")
        retry = replace(msg, payload=msg.payload.copy())
        self.assertEqual(r.step(89, retry).cycles[0].result.acks, (accepted,))
        steps = [r.frame(i) for i in range(4)]
        applied = steps[2].cycles[0].result.acks[0]
        self.assertEqual(applied.result, "APPLIED")
        before = steps[-1].cycles[0].result
        for mission in ("M", "M2"):
            new = r.command()
            new.payload["mission_id"] = mission
            replacement = replace(r.plan, leg=replace(r.plan.leg, mission_id=mission))
            step = r.step(r.now+1, new, request=replacement, fix=r.fix)
            self.assertEqual(step.rejection, "BUSY")
            self.assertEqual(step.cycles[0].result.permit, before.permit)
            self.assertFalse(step.cycles[0].outputs)
        step = r.step(r.now+1, retry, request=r.plan, fix=r.fix)
        self.assertIsNone(step.rejection)
        self.assertEqual(step.cycles[0].result.acks, (applied,))
        self.assertEqual(step.cycles[0].result.status, before.status)
        self.assertEqual(step.cycles[0].result.permit, before.permit)
        self.assertFalse(step.cycles[0].outputs)
        self.assertEqual(r.motor.pwm, (.4, .4))
        conflict = replace(msg, payload=dict(msg.payload, max_pwm=.2))
        self.assertEqual(r.step(r.now+1, conflict).rejection, "ID_CONFLICT")
        self.assertEqual(r.step(r.now+1, msg, request=replace(r.plan, stop_id="other")).rejection,
                         "ID_CONFLICT")
        for i in (4, 5, 6):
            r.frame(i)
        self.assert_terminal_once(r, r.step(r.now+1), "COMPLETED", "DESTINATION_REACHED")
        late = r.step(r.now+1, retry)
        self.assertEqual(late.cycles[0].result.acks, (applied,))
        self.assertIsNone(late.event)
        self.assertEqual(r.runner.status.state, State.STANDBY)
        self.assertFalse(late.cycles[0].outputs)

    def test_bad_body_with_original_id_cannot_hide_behind_retry(self):
        for first in (True, False):
            with self.subTest(invalid_first=first):
                r = self.setup_run()
                msg = r.command()
                r.step(88, msg, request=r.plan, fix=r.fix)
                r.frame(0)
                r.frame(1)
                bad = replace(msg, payload=dict(msg.payload, max_pwm=2.))
                batch = (bad, msg) if first else (msg, bad)
                # On this frame 2A would normally grant the first PWM.
                step = r.frame(2, concurrent=batch)
                self.assert_stopping(r, step)
                self.assertEqual(step.rejection, "OUT_OF_RANGE")
                self.assertIn("OUT_OF_RANGE", [a.reason for a in step.cycles[0].result.acks])
                self.assert_terminal_once(r, r.step(r.now+1), "CANCELLED", "INVALID_EDGE_INPUT")

    def test_retained_and_malformed_without_command_id(self):
        r = self.moving()
        msg = r.command()
        del msg.payload["command_id"]
        ignored = r.step(r.now+1, replace(msg, retained=True))
        self.assertIn("RETAINED", ignored.cycles[0].result.drops)
        self.assertEqual(r.motor.pwm, (.4, .4))
        step = r.step(r.now+1, msg, r.command())
        self.assert_stopping(r, step)
        self.assertIn("BAD_PAYLOAD", step.cycles[0].result.drops)
        self.assert_terminal_once(r, r.step(r.now+1), "CANCELLED", "INVALID_EDGE_INPUT")

    def test_bad_start_does_not_preempt_stop_or_hazard(self):
        for other, kind, reason, state in [
                ((cancel(),), "CANCELLED", "OPERATOR", State.STANDBY),
                ((cancel(), Obstacle()), "ABORTED", "OBSTACLE", State.BLOCKED),
                ((Fault("SENSOR"),), "ABORTED", "SENSOR", State.FAULT)]:
            for first in (False, True):
                with self.subTest(reason=reason, invalid_first=first):
                    r = self.moving()
                    bad = r.command()
                    del bad.payload["mission_id"]
                    batch = (bad, *other) if first else (*other, bad)
                    step = r.step(r.now+1, *batch)
                    self.assert_stopping(r, step)
                    self.assertIn("BAD_PAYLOAD", [a.reason for a in step.cycles[0].result.acks])
                    self.assert_terminal_once(r, r.step(r.now+1), kind, reason)
                    self.assertEqual(r.runner.status.state, state)


class DeadlineTests(GuardTests):
    def pending(self):
        r = self.setup_run()
        r.plan = replace(r.plan, timeout_ms=180)
        r.motor.auto_reply = False
        r.begin()
        self.assertEqual(r.now, 88)
        for i in range(7):
            step = r.frame(i)
        self.assert_stopping(r, step)
        req = step.cycles[-1].result.stop
        self.assertEqual((req.requested_ms, req.deadline_ms), (263, 563))
        return r, req

    def test_deadline_without_intermediate_steps(self):
        for arrival, process in ((267, 267), (268, 268), (288, 288), (267, 288)):
            with self.subTest(arrival=arrival, process=process):
                r, req = self.pending()
                r.now = arrival
                r.motor.reply(StopReply(req.stop_id, "stop_returned"))
                step = r.step(process)
                self.assertEqual(step.event.stop_request_id, req.stop_id)
                self.assertEqual(r.runner.status.motor_output, "ZERO_CONFIRMED")
                self.assertEqual(r.runner.status.state, State.STANDBY)
                if process < 268:
                    self.assert_terminal_once(r, step, "COMPLETED", "DESTINATION_REACHED")
                else:
                    self.assert_terminal_once(r, step, "ABORTED", "MISSION_TIMEOUT")

    def test_timeout_retains_original_stop_and_waits_for_ack(self):
        r, req = self.pending()
        for ms in (268, 270, 280):
            hold = r.step(ms)
            self.assertEqual((hold.phase, hold.reason), ("STOPPING", "MISSION_TIMEOUT"))
            self.assertIsNone(hold.event)
            self.assertEqual(hold.cycles[0].result.stop, req)
            self.assertFalse(hold.cycles[0].outputs)
            self.assertFalse(hold.cycles[0].result.acks)
        r.now = 288
        r.motor.reply(StopReply(req.stop_id, "stop_returned"))
        self.assert_terminal_once(r, r.step(288), "ABORTED", "MISSION_TIMEOUT")

    def test_stop_failure_and_loss_outrank_mission_timeout(self):
        for mode in ("failed", "lost", "late"):
            with self.subTest(mode=mode):
                r, req = self.pending()
                self.assertIsNone(r.step(268).event)
                r.now = 288 if mode == "failed" else req.deadline_ms
                if mode != "lost":
                    r.motor.reply(StopReply(req.stop_id, "failed" if mode == "failed" else "stop_returned"))
                self.assert_terminal_once(r, r.step(r.now), "ABORTED", "STOP_UNCONFIRMED")
                self.assertEqual(r.runner.status.state, State.FAULT)
                self.assertEqual(r.runner.status.motor_output, "UNKNOWN")

    def test_cancel_or_inhibit_at_deadline_cannot_complete_or_restart(self):
        for other, state in ((cancel(), State.STANDBY), (Obstacle(), State.BLOCKED),
                             (Fault("SENSOR"), State.FAULT)):
            with self.subTest(state=state):
                r, req = self.pending()
                r.now = 268
                r.motor.reply(StopReply(req.stop_id, "stop_returned"))
                step = r.step(268, other)
                self.assertIn(step.event.type, ("CANCELLED", "ABORTED"))
                self.assertEqual(r.runner.status.state, state)
                self.assertIsNone(r.frame(6).event)
                self.assertFalse(any(r.motor.pwm))


class PolicyGuardTests(GuardTests):
    def test_bad_reverse_on_slow_and_arrival_frames(self):
        for i in (4, 6):
            for pair in ((-.9, .1), (.1, -.045001), (-.01, -.01)):
                with self.subTest(frame=i, pwm=pair):
                    r = self.moving()
                    for j in range(4, i):
                        r.frame(j)
                    r.override_pwm = pair
                    step = r.frame(i)
                    self.assert_stopping(r, step)
                    self.assertIn("INFERENCE_ERROR", [rec.reason for rec in step.cycles[0].result.records])
                    self.assert_terminal_once(r, r.step(r.now+1), "ABORTED", "INFERENCE_ERROR")
                    self.assertEqual(r.runner.status.state, State.FAULT)

    def test_signed_boundary_and_normal_arrival(self):
        for pwm in ((-.045, .1), (.2, -.09), (-.055556, .1234566), (.2, .2)):
            with self.subTest(pwm=pwm):
                r = self.moving()
                r.override_pwm = pwm
                for i in (4, 5):
                    self.assertEqual(r.frame(i).phase, "SLOW")
                    self.assertEqual(r.motor.pwm, pwm)
                self.assert_stopping(r, r.frame(6))
                self.assert_terminal_once(r, r.step(r.now+1), "COMPLETED", "DESTINATION_REACHED")

    def test_invalid_types_nonfinite_and_limit_cannot_be_zeroed_into_success(self):
        for pwm in ((False, .1), [.1, .1], (.1,), (float("inf"), .1), (.1, float("nan")),
                    (.1, .200001)):
            with self.subTest(pwm=pwm):
                r = self.moving()
                r.frame(4)
                r.frame(5)
                r.override_pwm = pwm
                self.assert_stopping(r, r.frame(6))
                self.assert_terminal_once(r, r.step(r.now+1), "ABORTED", "INFERENCE_ERROR")
