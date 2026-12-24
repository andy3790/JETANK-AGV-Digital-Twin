"""Stop races with a virtual AGV clock and the real memory motor boundary."""

from dataclasses import replace
from itertools import permutations
from threading import Event, get_ident
import unittest

import numpy as np

from agv_system.control import (
    ChecksPassed, Connected, Fault, LockResult, Message, Observation, State, StopReply, ViewFrame,
)
from agv_system.edge import Frame
from agv_system.edge.demo import Scenario, violations
from agv_system.edge.motor import ZERO


def stop(op="STOP"):
    return Message("cmd/stop", dict(op=op, command_id=op, reason="OPERATOR"))


class StopScenarios(unittest.TestCase):
    def scenario(self):
        s = Scenario()
        self.addCleanup(s.service.close)
        return s

    def armed(self):
        s = self.scenario()
        s.mode(60, "MANUAL")
        s.step(70)
        s.frame(100, 1)
        s.step(101, s.manual(1, 1))
        s.frame(150, 2)
        self.assertTrue(s.status.manual_armed)
        return s

    def moving(self):
        s = self.armed()
        s.step(151, s.manual(2, 2, 1., 0., True))
        self.assertEqual(s.motor.pwm, (.13, .13))
        return s

    def third_frame(self):
        s = self.scenario()
        s.auto(.2)
        s.frame(100, 1)
        s.frame(120, 2)
        s.frames.offer(Frame(s.boot, 3, 140, np.zeros((224, 224, 3), np.uint8)))
        s.step(140)
        s.service.wait_inference()
        self.assertEqual(s.status.state, State.AUTO_ACQUIRE)
        return s


class StopTests(StopScenarios):
    def test_shutdown_during_receive_or_final_motor_check(self):
        for manual in (False, True):
            for at_motor in (False, True):
                with self.subTest(manual=manual, at_motor=at_motor):
                    s = self.armed() if manual else self.third_frame()
                    shutdown = Event()
                    owner, clock = get_ident(), s.motor._clock
                    reads = 0

                    def receipt_clock():
                        nonlocal reads
                        if get_ident() == owner:
                            reads += 1
                            if reads == 2:  # Poll first, motor receipt second.
                                shutdown.set()
                        return clock()

                    def receive():
                        if at_motor:
                            s.motor._clock = receipt_clock
                        else:
                            shutdown.set()
                        return (s.manual(2, 2, 1., 0., True),) if manual else ()

                    s.service.run(receive, shutdown)
                    cycles = list(s.history())
                    writes = [w for c in cycles for w in c.outputs]
                    self.assertEqual([w for w in writes if any(w.pwm)], [])
                    self.assertEqual(writes[-1].reason, "exit")
                    self.assertEqual(writes[-1].pwm, ZERO)
                    self.assertTrue(any(w.reason == "stop" and w.epoch > 2 for w in writes))
                    self.assertTrue(any(r.reason == "SERVICE_EXIT" for c in cycles for r in c.result.records))
                    self.assertEqual(s.status.state, State.STANDBY)
                    self.assertEqual(s.status.motor_output, "ZERO_CONFIRMED")
                    self.assertEqual(violations(cycles), 0)

    def test_shutdown_preserves_operator_stops_fault_and_lock_write(self):
        s = self.moving()
        shutdown = Event()

        def receive():
            shutdown.set()
            return (s.manual(3, 2, 1., 0., True), stop(), Fault("CAMERA"), stop("LOCK_STOP"))

        s.service.run(receive, shutdown)
        cycles = list(s.history())
        writes = [w for c in cycles for w in c.outputs]
        self.assertEqual([w.pwm for w in writes if any(w.pwm)], [(.13, .13)])
        self.assertEqual([w.reason for w in writes[-2:]], ["stop", "exit"])
        self.assertEqual(s.status.state, State.FAULT)
        self.assertIn("STOP_LOCKED", s.status.inhibits)
        self.assertTrue(s.service.result.lock_write.locked)
        self.assertEqual(s.status.motor_output, "ZERO_CONFIRMED")
        acks = {(a.command_id, a.result) for c in cycles for a in c.result.acks}
        for op in ("STOP", "LOCK_STOP"):
            self.assertIn((op, "ACCEPTED"), acks)
            self.assertNotIn((op, "APPLIED"), acks)
        self.assertTrue(any(r.reason == "CAMERA" for c in cycles for r in c.result.records))

    def test_predicted_stop_id_before_motor_issue_cannot_confirm(self):
        s = self.moving()
        s.motor.auto_reply = False
        poll = s.motor._poll

        def preempt():
            events = poll()
            s.motor._poll = poll
            s.motor.reply(StopReply("demo:stop:3", "stop_returned"))
            return events

        s.motor._poll = preempt
        c = s.step(160, stop())
        req = c.result.stop
        self.assertEqual(req.stop_id, "demo:stop:3")
        self.assertEqual([(w.reason, w.pwm, w.stop_id) for w in c.outputs],
                         [("stop", ZERO, req.stop_id)])
        c = s.step(161)
        self.assertIn("STALE_STOP", c.result.drops)
        self.assertEqual((s.status.state, s.status.motor_output), (State.STOPPING, "UNKNOWN"))
        self.assertEqual(c.result.stop, req)
        self.assertEqual(s.step(req.deadline_ms - 1).result.stop, req)
        c = s.step(req.deadline_ms)
        self.assertEqual((s.status.state, s.status.motor_output), (State.FAULT, "UNKNOWN"))
        self.assertEqual(c.result.acks[0].result, "ABORTED")
        self.assertEqual(s.motor.pwm, ZERO)

    def test_only_first_verified_reply_after_issue_can_finish(self):
        for result in ("stop_returned", "already_stopped", "failed"):
            with self.subTest(result=result):
                s = self.moving()
                s.motor.auto_reply = False
                req = s.step(160, stop()).result.stop
                s.motor.reply(StopReply("demo:stop:1", "stop_returned"))
                s.motor.reply(StopReply(req.stop_id, "already_stopped"))
                c = s.step(161)
                self.assertIn("STALE_STOP", c.result.drops)
                self.assertIn("UNVERIFIED_STOP", c.result.drops)
                self.assertEqual(c.result.stop, req)
                s.now = req.deadline_ms - 1
                s.motor.reply(StopReply(req.stop_id, result, verified=True))
                other = "stop_returned" if result == "failed" else "failed"
                s.motor.reply(StopReply(req.stop_id, other))
                c = s.step(s.now)
                self.assertIn("STALE_STOP", c.result.drops)
                self.assertEqual(len(c.result.acks), 1)
                if result == "failed":
                    self.assertEqual((s.status.state, s.status.motor_output), (State.FAULT, "UNKNOWN"))
                    self.assertEqual(c.result.acks[0].result, "ABORTED")
                else:
                    self.assertEqual((s.status.state, s.status.motor_output), (State.STANDBY, "ZERO_CONFIRMED"))
                    self.assertEqual(c.result.acks[0].result, "APPLIED")
                s.motor.reply(StopReply(req.stop_id, other))
                c = s.step(s.now + 1)
                self.assertIn("STALE_STOP", c.result.drops)
                self.assertFalse(c.result.acks)
                self.assertEqual(s.motor.pwm, ZERO)

    def test_motor_forwards_only_current_terminal_response(self):
        s = self.moving()
        s.motor.auto_reply = False
        req = s.step(160, stop()).result.stop
        valid = StopReply(req.stop_id, "failed")
        s.motor.reply(StopReply("demo:stop:1", "stop_returned"))
        s.motor.reply(StopReply(req.stop_id, "already_stopped"))
        s.motor.reply(valid)
        s.motor.reply(StopReply(req.stop_id, "stop_returned"))
        delivered = []
        poll = s.motor._poll

        def inspect():
            events, drops = poll()
            delivered.extend(events)
            return events, drops

        s.motor._poll = inspect
        result = s.step(161).result
        self.assertEqual(delivered, [valid])
        self.assertEqual(result.drops, ("STALE_STOP", "UNVERIFIED_STOP", "STALE_STOP"))
        self.assertEqual(result.status.state, State.FAULT)
        self.assertEqual(s.motor.pwm, ZERO)

    def test_response_at_or_after_deadline(self):
        for late in (0, 1):
            with self.subTest(late=late):
                s = self.moving()
                s.motor.auto_reply = False
                req = s.step(160, stop()).result.stop
                s.now = req.deadline_ms + late
                s.motor.reply(StopReply(req.stop_id, "stop_returned"))
                c = s.step(s.now)
                self.assertEqual((s.status.state, s.status.motor_output), (State.FAULT, "UNKNOWN"))
                self.assertIn("STALE_STOP", c.result.drops)
                self.assertEqual(s.motor.pwm, ZERO)

    def test_same_ms_after_issue_and_timely_arrival_but_late_poll(self):
        for delay in (0, 300):
            with self.subTest(delay=delay):
                s = self.moving()
                s.motor.auto_reply = False
                req = s.step(160, stop()).result.stop
                # Arrival order under the motor lock disambiguates equal timestamps.
                s.motor.reply(StopReply(req.stop_id, "stop_returned"))
                c = s.step(160 + delay)
                if delay:
                    self.assertEqual((s.status.state, s.status.motor_output), (State.FAULT, "UNKNOWN"))
                    self.assertIn("STALE_STOP", c.result.drops)
                else:
                    self.assertEqual((s.status.state, s.status.motor_output), (State.STANDBY, "ZERO_CONFIRMED"))
                self.assertEqual(s.motor.pwm, ZERO)

    def test_no_reply_on_shutdown_cannot_report_zero_confirmed(self):
        s = self.moving()
        s.motor.auto_reply = False
        shutdown = Event()

        def receive():
            shutdown.set()
            return (stop("LOCK_STOP"),)

        s.service.run(receive, shutdown)
        writes = [w for c in s.history() for w in c.outputs]
        self.assertEqual([(w.reason, w.pwm) for w in writes[-2:]], [("stop", ZERO), ("exit", ZERO)])
        self.assertEqual((s.status.state, s.status.motor_output), (State.STOPPING, "UNKNOWN"))
        self.assertTrue(s.service.result.lock_write.locked)

    def test_external_reply_never_swallows_stop_lock_or_fault(self):
        for signal in (stop(), stop("LOCK_STOP"), Fault("CAMERA")):
            for first in (True, False):
                with self.subTest(signal=signal, first=first):
                    s = self.moving()
                    s.motor.auto_reply = False
                    forged = StopReply("demo:stop:1", "stop_returned")
                    pair = (forged, signal) if first else (signal, forged)
                    c = s.step(160, *pair)
                    self.assertEqual(s.motor.pwm, ZERO)
                    self.assertEqual([(w.reason, w.pwm) for w in c.outputs], [("stop", ZERO)])
                    self.assertEqual(s.status.state, State.STOPPING)
                    self.assertIsNone(c.result.permit)
                    self.assertIn("INVALID_EDGE_INPUT", c.result.drops)
                    req = c.result.stop
                    self.assertEqual(s.step(161).result.stop, req)
                    s.motor.reply(StopReply(req.stop_id, "stop_returned"))
                    s.step(162)
                    self.assertEqual(s.status.motor_output, "ZERO_CONFIRMED")
                    if isinstance(signal, Fault):
                        self.assertEqual(s.status.state, State.FAULT)
                        self.assertIn("CAMERA", [r.reason for r in c.result.records])
                    elif signal.payload["op"] == "LOCK_STOP":
                        self.assertEqual(s.status.state, State.STOP_LOCKED)
                        self.assertTrue(c.result.lock_write.locked)
                        self.assertEqual(s.service.result.lock_write, c.result.lock_write)
                        applied = s.step(163, LockResult(c.result.lock_write.request_id, True))
                        self.assertIn(("LOCK_STOP", "APPLIED"),
                                      [(a.command_id, a.result) for a in applied.result.acks])
                    else:
                        self.assertEqual(s.status.state, State.STANDBY)

    def test_invalid_input_with_motion_clears_previous_pwm(self):
        for invalid in (StopReply("demo:stop:3", "stop_returned"), ViewFrame("demo", 3, 160),
                        Observation("demo", "R", "M", 2, 3, 160, True), object()):
            for first in (True, False):
                with self.subTest(invalid=invalid, first=first):
                    s = self.moving()
                    move = s.manual(3, 2, 1., 0., True)
                    pair = (invalid, move) if first else (move, invalid)
                    c = s.step(160, *pair)
                    self.assertEqual(s.motor.pwm, ZERO)
                    self.assertIsNone(c.result.permit)
                    self.assertIsNotNone(c.result.stop)
                    self.assertIn("INVALID_EDGE_INPUT", c.result.drops)
                    self.assertTrue(c.outputs)
                    self.assertTrue(all(w.pwm == ZERO for w in c.outputs))

    def test_invalid_input_with_pending_auto_or_bad_stop(self):
        s = self.third_frame()
        c = s.step(141, StopReply("demo:stop:3", "stop_returned"))
        self.assertEqual(s.status.state, State.STOPPING)
        self.assertIsNone(c.result.permit)
        self.assertTrue(all(w.pwm == ZERO for w in c.outputs))
        s = self.moving()
        c = s.step(160, object(), Message("cmd/stop", {}), s.manual(3, 2, 1., 0., True))
        self.assertEqual(s.status.state, State.STOPPING)
        self.assertIn("BAD_PAYLOAD", c.result.drops)
        self.assertEqual(s.motor.pwm, ZERO)

    def test_malformed_message_cannot_ride_with_a_new_press(self):
        for first in (False, True):
            with self.subTest(first=first):
                s = self.armed()
                move = s.manual(2, 2, 1., 0., True)
                malformed = Message("cmd/manual", {})
                pair = (malformed, move) if first else (move, malformed)
                c = s.step(151, *pair)
                self.assertIn("BAD_PAYLOAD", c.result.drops)
                self.assertIsNone(c.result.permit)
                self.assertEqual(s.motor.pwm, ZERO)
                self.assertTrue(all(w.pwm == ZERO for w in c.outputs))

    def test_replacement_discards_old_session_even_with_internal_input(self):
        for pair in permutations((Connected("C2"), StopReply("bogus", "stop_returned"))):
            with self.subTest(first=pair[0]):
                s = self.moving()
                old_tick, epoch = s.tick, s.status.drive_epoch
                change = s.step(152, *pair).result
                confirmed = s.step(153).result
                mode = s.mode(154, "MANUAL").result
                s.step(155)
                s.frame(200, 3)
                neutral = s.step(201, s.manual(1, 3)).result
                s.frame(250, 4)
                press = s.step(251, s.manual(2, 4, 1., 0., True)).result
                cycles = [c for c in s.history() if c.ms >= 152]
                self.assertEqual([(w.ms, w.pwm) for c in cycles for w in c.outputs], [(152, ZERO)])
                self.assertTrue(all(c.result.permit is None for c in cycles))
                self.assertEqual((change.tick.connection_id, change.tick.tick_id), ("C2", old_tick + 1))
                self.assertIn("INVALID_EDGE_INPUT", change.drops)
                self.assertEqual(change.stop.drive_epoch, epoch + 1)
                self.assertEqual(confirmed.status.motor_output, "ZERO_CONFIRMED")
                self.assertEqual((mode.acks[0].result, mode.acks[0].reason), ("REJECTED", "BAD_SESSION"))
                for result in (neutral, press):
                    self.assertIn("BAD_SESSION", result.drops)
                self.assertEqual((s.status.connection_id, s.status.session_id, s.status.authority),
                                 ("C2", None, "NONE"))
                self.assertEqual((s.status.state, s.status.run_id, s.status.mission_id),
                                 (State.LINK_LOST, "R", None))
                self.assertEqual(s.status.last_manual_seq, 0)
                self.assertEqual(s.motor.pwm, ZERO)

                # An old tick is unusable even with C2 and a new session ID.
                s.link = lambda: dict(boot_id=s.boot, connection_id="C2", session_id="S2", tick_id=s.tick)
                claim = Message("cmd/control", dict(s.link(), op="CLAIM", command_id="old-tick",
                                expected_rev=s.status.state_rev, tick_id=old_tick))
                self.assertEqual(s.step(252, claim).result.acks[0].reason, "STALE_TICK")
                self.assertEqual(s.control(253, "CLAIM").result.acks[0].result, "APPLIED")
                s.step(254, s.echo(), ChecksPassed())
                self.assertEqual(s.control(255, "RESET").result.acks[0].result, "APPLIED")
                s.mode(256, "MANUAL")
                s.step(257)
                s.frame(305, 5)
                s.step(306, s.manual(1, 5))
                s.frame(355, 6)
                new = s.step(356, s.manual(2, 6, 1., 0., True))
                self.assertEqual((s.status.session_id, s.status.state), ("S2", State.MANUAL_ACTIVE))
                self.assertGreater(new.result.permit.drive_epoch, epoch + 1)
                self.assertEqual([(w.ms, w.pwm) for c in s.history() for w in c.outputs if any(w.pwm)],
                                 [(356, (.13, .13))])

    def test_replacement_with_stop_lock_fault_permutations(self):
        for signal in (stop(), stop("LOCK_STOP"), Fault("CAMERA")):
            for batch in permutations((Connected("C2"), StopReply("bogus", "stop_returned"), signal)):
                with self.subTest(batch=batch):
                    s = self.moving()
                    epoch = s.status.drive_epoch
                    c = s.step(152, *batch)
                    r = c.result
                    self.assertEqual([(w.reason, w.pwm) for w in c.outputs], [("stop", ZERO)])
                    self.assertEqual((r.status.connection_id, r.status.session_id), ("C2", None))
                    self.assertEqual((r.status.drive_epoch, r.status.state), (epoch + 1, State.STOPPING))
                    self.assertIn("LINK_LOST", r.status.inhibits)
                    self.assertIsNone(r.permit)
                    self.assertIsNone(r.status.mission_id)
                    done = s.step(153).result
                    self.assertEqual(done.status.motor_output, "ZERO_CONFIRMED")
                    self.assertEqual(s.motor.pwm, ZERO)
                    if isinstance(signal, Fault):
                        self.assertIn("CAMERA", [x.reason for x in r.records])
                        self.assertEqual(done.status.state, State.FAULT)
                    else:
                        op = signal.payload["op"]
                        self.assertEqual([(a.command_id, a.result) for a in r.acks], [(op, "ACCEPTED")])
                        if op == "LOCK_STOP":
                            self.assertTrue(r.lock_write.locked)
                            self.assertEqual(r.lock_write, done.lock_write)
                            self.assertFalse(done.acks)
                            done = s.step(154, LockResult(r.lock_write.request_id, True)).result
                        self.assertEqual([(a.command_id, a.result) for a in done.acks], [(op, "APPLIED")])
                        self.assertIsNone(done.permit)
                        self.assertIsNone(done.status.session_id)

    def test_poll_processing_deadline_step_and_close(self):
        for start, end in ((459, 459), (459, 460), (459, 461), (460, 460)):
            for reply in ("match", "duplicate", "missing", "stale", "early"):
                for closing in (False, True):
                    with self.subTest(start=start, end=end, reply=reply, closing=closing):
                        s = self.moving()
                        s.motor.auto_reply = False
                        if reply in ("early", "duplicate"):
                            s.motor.reply(StopReply("demo:stop:3", "stop_returned"))
                        issued = s.step(160, stop())
                        req = issued.result.stop
                        self.assertEqual((req.stop_id, req.deadline_ms), ("demo:stop:3", 460))
                        self.assertEqual([(w.stop_id, w.pwm) for w in issued.outputs], [(req.stop_id, ZERO)])
                        s.now = 458
                        if reply in ("match", "duplicate"):
                            s.motor.reply(StopReply(req.stop_id, "stop_returned"))
                        if reply == "duplicate":
                            s.motor.reply(StopReply(req.stop_id, "failed"))
                        if reply == "stale":
                            s.motor.reply(StopReply("demo:stop:1", "stop_returned"))
                        poll = s.motor._poll

                        def advance():
                            events = poll()
                            s.now = end
                            return events

                        s.motor._poll = advance
                        s.now = start
                        if closing:
                            s.service.close()
                        else:
                            s.step(start)
                        r = s.service.result
                        if end >= 460:
                            expected = (State.FAULT, "UNKNOWN", ["ABORTED"])
                        elif reply in ("match", "duplicate"):
                            expected = (State.STANDBY, "ZERO_CONFIRMED", ["APPLIED"])
                        else:
                            expected = (State.STOPPING, "UNKNOWN", [])
                            self.assertEqual(r.stop, req)
                        self.assertEqual((s.status.state, s.status.motor_output, [a.result for a in r.acks]),
                                         expected)
                        self.assertIsNone(r.permit)
                        self.assertEqual((s.status.drive_epoch, s.status.session_id), (req.drive_epoch, "S"))
                        self.assertTrue(all(w.pwm == ZERO for c in s.history() if c.ms >= 160 for w in c.outputs))
                        self.assertEqual(s.motor.pwm, ZERO)

    def test_close_second_poll_crosses_deadline_without_reply(self):
        s = self.moving()
        s.motor.auto_reply = False
        req = s.step(160, stop()).result.stop
        poll = s.motor._poll
        calls = 0

        def advance():
            nonlocal calls
            calls += 1
            result = poll()
            if calls == 2:
                s.now = req.deadline_ms
            return result

        s.motor._poll = advance
        s.now = req.deadline_ms - 1
        s.service.close()
        self.assertEqual((s.status.state, s.status.motor_output), (State.FAULT, "UNKNOWN"))
        self.assertEqual(s.service.result.acks[0].result, "ABORTED")
        self.assertEqual(s.motor.pwm, ZERO)

    def rejected_start(self):
        s = self.scenario()
        s.mode(60, "AUTO")
        s.step(70)
        bad = Message("cmd/control", dict(**s.link(), command_id="rejected", op="START_AUTO",
                      expected_rev=s.status.state_rev, run_id="R", mission_id="old",
                      task="FOLLOW_LINE", loss_policy="STOP", max_pwm=.5))
        ack = s.step(79, bad).result.acks[0]
        self.assertEqual(ack.reason, "OUT_OF_RANGE")
        s.start_auto(80, "new", .3)
        for i in (1, 2, 3):
            s.frame(80 + i * 20, i)
        self.assertEqual(s.motor.pwm, (.15, .3))
        return s, bad, ack

    def test_rejected_retry_preserves_mission_and_fresh_observation(self):
        s, bad, ack = self.rejected_start()
        before = s.service.result
        retry = replace(bad, payload=dict(reversed(list(bad.payload.items()))))
        c = s.step(141, retry)
        self.assertEqual(c.result.acks, (ack,))
        self.assertEqual(c.result.status, before.status)
        self.assertEqual(c.result.permit, before.permit)
        self.assertFalse(c.outputs)
        self.assertEqual(s.motor.pwm, (.15, .3))
        s.frames.offer(Frame(s.boot, 4, 160, np.zeros((224, 224, 3), np.uint8)))
        s.step(160)
        s.service.wait_inference()
        c = s.step(161, bad, retry)
        self.assertEqual(c.result.acks, (ack, ack))
        self.assertEqual((s.status.state, s.status.mission_id, s.status.drive_epoch),
                         (State.AUTO_ACTIVE, "new", before.status.drive_epoch))
        self.assertEqual([(w.permit.frame_id, w.pwm) for w in c.outputs], [(4, (.15, .3))])
        self.assertIsNone(c.result.stop)
        self.assertEqual(violations(s.history()), 0)

    def test_rejected_retry_does_not_mask_fresh_error_or_conflict(self):
        for first in (True, False):
            for error in ("BAD_PAYLOAD", "OUT_OF_RANGE"):
                with self.subTest(first=first, error=error):
                    s, bad, ack = self.rejected_start()
                    conflict = replace(bad, payload=dict(bad.payload, max_pwm=.2))
                    c = s.step(141, bad, conflict)
                    self.assertEqual(c.result.acks[0], ack)
                    self.assertEqual(c.result.acks[1].reason, "ID_CONFLICT")
                    self.assertFalse(c.outputs)
                    self.assertEqual(s.status.mission_id, "new")
                    data = dict(bad.payload)
                    if error == "BAD_PAYLOAD":
                        del data["max_pwm"]
                    else:
                        data["max_pwm"] = 2.
                    invalid = replace(bad, payload=data)
                    batch = (bad, invalid) if first else (invalid, bad)
                    s.frames.offer(Frame(s.boot, 4, 160, np.zeros((224, 224, 3), np.uint8)))
                    s.step(160)
                    s.service.wait_inference()
                    c = s.step(161, *batch)
                    self.assertEqual(c.result.acks[0 if first else 1], ack)
                    self.assertEqual(c.result.acks[1 if first else 0].reason, error)
                    self.assertEqual(s.status.state, State.STOPPING)
                    self.assertIsNone(c.result.permit)
                    self.assertIsNone(s.status.mission_id)
                    self.assertEqual([w.pwm for w in c.outputs], [ZERO])
                    self.assertEqual(s.step(162).result.status.motor_output, "ZERO_CONFIRMED")

    def test_same_revision_cached_and_new_rejections_with_equal_fields(self):
        for malformed in (False, True):
            with self.subTest(malformed=malformed):
                s = self.armed()
                # A well-formed request with an unsupported mode is cached.
                bad = Message("cmd/control", dict(**s.link(), command_id="bad", op="SET_MODE",
                              expected_rev=s.status.state_rev, run_id="R", mode="INVALID"))
                ack = s.step(150, bad).result.acks[0]
                self.assertEqual(ack.reason, "BAD_PAYLOAD")
                retry = replace(bad, payload=bad.payload.copy())
                # A schema error is checked before cache lookup. 2A reports
                # the same ACK fields, but this one must still block the press.
                if malformed:
                    del retry.payload["mode"]
                move = s.manual(2, 2, 1., 0., True)
                c = s.step(151, retry, move)
                self.assertEqual(c.result.acks[0], ack)
                self.assertEqual(c.result.permit is None, malformed)
                self.assertEqual([w.pwm for w in c.outputs], [ZERO if malformed else (.13, .13)])
                self.assertEqual(s.status.state, State.STOPPING if malformed else State.MANUAL_ACTIVE)


if __name__ == "__main__":
    unittest.main()
