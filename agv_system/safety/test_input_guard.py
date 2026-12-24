"""Rejected wire inputs must not ride an existing or newly issued permit."""

from dataclasses import replace
import unittest
from unittest.mock import patch

from agv_system.control import (
    Connected, Disconnected, Fault, LockResult, Message, Obstacle, StopReply, ViewFrame,
)

from .trials import Trial, stop


INVALID = "INVALID_EDGE_INPUT"


def missing(message, field):
    body = message.payload.copy()
    del body[field]
    return replace(message, payload=body)


def acquiring():
    g = Trial()
    g.request = g.start()
    g.step(110, g.request)
    for t in (135, 160):
        g.step(t, g.sample())
    return g


class InputGuardTests(unittest.TestCase):
    def stop_cycle(self, g, *events, reason=INVALID, dt=25):
        epoch = g.s.drive_epoch
        self.delayed = g.sample(dt=dt) if g.drive.leg else None
        motor = g.drive.motor
        # Inspect every submission, including a hypothetical transient write
        # that would be invisible in the final PWM and Trial.trace snapshot.
        with patch.object(motor, "apply", wraps=motor.apply) as apply:
            r = g.step(g.t + dt, *events)
        apply.assert_called_once()
        submitted = apply.call_args.args[1]
        self.assertIsNone(submitted.permit)
        self.assertIsNone(r.permit)
        self.assertIsNotNone(r.stop)
        self.assertEqual(submitted.stop, r.stop)
        self.assertEqual(r.status.state, "STOPPING")
        self.assertEqual(r.status.drive_epoch, epoch + 1)
        self.assertEqual((r.stop.requested_ms, r.stop.deadline_ms), (g.t, g.t + 300))
        self.assertEqual((g.drive.output.stop_id, g.drive.output.pwm), (r.stop.stop_id, (0., 0.)))
        self.assertEqual(motor.pwm, (0., 0.))
        self.assertIsNone(motor.until_ms)
        self.assertEqual([e.reason for e in r.records if e.type == "STOPPING"], [reason])
        self.assertNotIn("AUTO_LOCAL", [e.type for e in r.records])
        return r

    def confirm(self, g, state="STANDBY", outcome=("CANCELLED", INVALID)):
        req = g.r.stop
        accepted = {a.command_id for a in g.r.acks if a.result == "ACCEPTED"}
        lock = g.r.lock_write
        pending = g.step(g.t + 1, StopReply("old", "stop_returned"),
                         StopReply(req.stop_id, "already_stopped"))
        self.assertEqual(pending.stop, req)
        self.assertEqual(pending.drops, ("STALE_STOP", "UNVERIFIED_STOP"))
        self.assertIsNone(g.drive.output)
        self.assertEqual(g.s.motor_output, "UNKNOWN")
        reply = StopReply(req.stop_id, "stop_returned")
        extra = (LockResult(lock.request_id, True),) if lock else ()
        done = g.step(g.t + 1, reply, *extra)
        self.assertEqual({a.command_id for a in done.acks if a.result == "APPLIED"}, accepted)
        self.assertEqual((g.s.state, g.s.motor_output), (state, "ZERO_CONFIRMED"))
        self.assertIsNone(g.s.mission_id)
        self.assertIsNone(g.drive.leg)
        self.assertIn("STALE_STOP", g.step(g.t + 1, reply).drops)
        if not g.s.connection_id:
            g.step(g.t + 1, Connected("C2"))
        for _ in range(3):
            g.step(g.t + 25, g.request, self.delayed)
            self.assertFalse(any(g.drive.motor.pwm))
            self.assertIsNone(g.r.permit)
            self.assertIsNone(g.drive.output)
        terminal = [(e["type"], e["reason"]) for c in g.trace for e in c["result"]["records"]
                    if e["type"] in ("CANCELLED", "COMPLETED", "ABORTED")]
        self.assertEqual(terminal, [outcome])

    def test_first_grant_both_orders(self):
        for error in ("BAD_PAYLOAD", "OUT_OF_RANGE"):
            for reverse in (False, True):
                with self.subTest(error=error, reverse=reverse):
                    g = acquiring()
                    bad = (missing(g.start(), "mission_id") if error == "BAD_PAYLOAD"
                           else g.start(max_pwm=2.))
                    pair = (bad, g.sample())
                    r = self.stop_cycle(g, *(pair[::-1] if reverse else pair))
                    self.assertEqual(g.t, 185)
                    self.assertIn(("REJECTED", error), [(a.result, a.reason) for a in r.acks])
                    self.assertIn((g.request.payload["command_id"], "APPLIED"),
                                  [(a.command_id, a.result) for a in r.acks])
                    self.assertEqual([e.type for e in r.records],
                                     ["AUTO_ACTIVE", "RUNNING", "CANCELLED", "STOPPING"])
                    self.confirm(g)

    def test_active_with_and_without_fresh_frame(self):
        for error in ("BAD_PAYLOAD", "OUT_OF_RANGE"):
            for fresh in (False, True):
                with self.subTest(error=error, fresh=fresh):
                    g = Trial()
                    g.active()
                    self.assertEqual(g.drive.motor.pwm, (.2, .2))
                    bad = (missing(g.start(), "mission_id") if error == "BAD_PAYLOAD"
                           else g.start(max_pwm=2.))
                    r = self.stop_cycle(g, bad, *((g.sample(),) if fresh else ()))
                    self.assertEqual((r.acks[0].result, r.acks[0].reason), ("REJECTED", error))
                    self.assertEqual(r.acks[-1].result, "ACCEPTED")
                    self.assertIsNotNone(r.tick)
                    self.confirm(g)

    def test_local_first_and_existing_permit(self):
        for first in (True, False):
            for fresh in (True, False):
                with self.subTest(first=first, fresh=fresh):
                    g = Trial()
                    g.active()
                    bad = g.start(max_pwm=2.)
                    g.lose()
                    if not first:
                        g.step(g.t + 25, g.sample())
                        self.assertTrue(any(g.drive.motor.pwm))
                    self.assertEqual(g.s.remaining_local_ms + g.t, 880)
                    r = self.stop_cycle(g, bad, *((g.sample(),) if fresh else ()))
                    self.assertEqual(r.acks[0].reason, "OUT_OF_RANGE")
                    self.assertIn("LINK_LOST", r.status.inhibits)
                    self.confirm(g, "LINK_LOST")

    def test_invalid_stop_and_ackless_inputs(self):
        for kind in ("stop", "no_id", "manual", "echo", "throttle"):
            with self.subTest(kind=kind):
                g = Trial()
                g.active()
                manual = Message("cmd/manual", dict(**g.link(), run_id="A", drive_epoch=g.s.drive_epoch,
                                 seq=1, deadman=True, throttle=2., steering=0., view_frame_id=1))
                bad = {"stop": stop("INVALID"), "no_id": missing(g.start(), "command_id"),
                       "manual": Message("cmd/manual", {}), "echo": Message("link/echo", {}),
                       "throttle": manual}[kind]
                r = self.stop_cycle(g, bad, g.sample(), StopReply("B:stop:3", "stop_returned"))
                self.assertIn("STALE_STOP", r.drops)
                rejected = [a.reason for a in r.acks if a.result == "REJECTED"]
                self.assertEqual(rejected, ["BAD_PAYLOAD"] if kind == "stop" else [])
                if kind != "stop":
                    self.assertIn("OUT_OF_RANGE" if kind == "throttle" else "BAD_PAYLOAD", r.drops)
                self.confirm(g)

    def test_retries_and_state_rejections_do_not_stop_or_refresh(self):
        g = Trial()
        old = g.start(max_pwm=.26)  # valid schema, above the approved segment limit
        ack, = g.step(105, old).acks
        self.assertEqual(ack.reason, "OUT_OF_RANGE")
        g.active()
        permit = g.r.permit
        conflict = replace(g.request, payload=dict(g.request.payload, max_pwm=.15))
        r = g.step(186, g.request, old, conflict, g.start(), replace(stop("INVALID"), retained=True))
        self.assertIs(r.acks[1], ack)
        self.assertEqual([a.reason for a in r.acks], ["OK", "OUT_OF_RANGE", "ID_CONFLICT", "WRONG_STATE"])
        self.assertEqual(r.drops, ("RETAINED",))
        self.assertEqual(r.permit, permit)
        self.assertIsNone(g.drive.output)
        g.step(211, old, old, g.sample())
        self.assertEqual(g.drive.output.permit.frame_id, 211)
        self.assertEqual(g.drive.motor.pwm, (.2, .2))
        self.assertFalse(g.r.records)

    def test_same_id_new_error_among_cached_replies(self):
        for reverse in (False, True):
            for cached in ("accepted", "rejected"):
                with self.subTest(reverse=reverse, cached=cached):
                    g = Trial()
                    old = g.start(max_pwm=.26)
                    g.step(105, old)
                    g.active()
                    retry = old if cached == "rejected" else g.request
                    bad = replace(retry, payload=dict(retry.payload, max_pwm=2.))
                    pair = (retry, bad)
                    r = self.stop_cycle(g, *(pair[::-1] if reverse else pair), g.sample())
                    self.assertEqual(r.acks[int(not reverse)].reason, "OUT_OF_RANGE")
                    self.confirm(g)

    def test_busy_and_replayed_rejection_do_not_cancel_handover(self):
        g = Trial()
        old = g.start(max_pwm=.26)
        rejected, = g.step(105, old).acks
        g.request = g.start()
        g.step(110, g.request)
        for t in (135, 160):
            g.step(t, g.sample())
        first = g.step(185, g.start(), g.request, old, g.sample())
        self.assertIn("BUSY", [a.reason for a in first.acks])
        self.assertTrue(any(g.drive.motor.pwm))
        loss = g.lose(old, replace(stop("INVALID"), retained=True))
        self.assertEqual(loss.acks, (rejected,))
        self.assertEqual(loss.drops, ("RETAINED",))
        self.assertEqual(g.s.state, "AUTO_LOCAL")
        self.assertEqual(g.s.drive_epoch, first.permit.drive_epoch + 1)
        self.assertIsNone(loss.permit)
        self.assertFalse(any(g.drive.motor.pwm))
        g.step(215, g.sample(), old)
        self.assertEqual(g.s.remaining_local_ms + g.t, 880)
        self.assertEqual(g.r.permit.frame_id, 215)
        self.assertTrue(any(g.drive.motor.pwm))

    def test_same_revision_equal_ack_fields_on_first_manual_press(self):
        for fresh in (False, True):
            with self.subTest(fresh=fresh):
                g = Trial(mode="MANUAL")
                g.step(150, ViewFrame("B", 1, 150))
                neutral = Message("cmd/manual", dict(**g.link(), run_id="A", drive_epoch=g.s.drive_epoch,
                                  seq=1, deadman=False, throttle=0., steering=0., view_frame_id=1))
                g.step(150, neutral)
                g.step(200, ViewFrame("B", 2, 200))
                unsupported = g.cmd("SET_MODE", run_id="A", mode="INVALID")
                cached, = g.step(200, unsupported).acks
                self.assertEqual(cached.reason, "BAD_PAYLOAD")
                move = replace(neutral, payload=dict(neutral.payload, tick_id=g.tick, seq=2,
                               deadman=True, throttle=.5, view_frame_id=2))
                if fresh:
                    r = self.stop_cycle(g, missing(unsupported, "mode"), move, dt=1)
                    self.assertEqual(r.acks[0], cached)
                    self.assertIsNot(r.acks[0], cached)
                else:
                    r = g.step(201, unsupported, move)
                    self.assertIs(r.acks[0], cached)
                    self.assertEqual(g.s.state, "MANUAL_ACTIVE")
                    self.assertTrue(any(g.drive.motor.pwm))

    def test_stop_hazard_and_loss_priority(self):
        loss = Disconnected("C")
        for other, kind, reason, target in (
            ((stop(),), "CANCELLED", "OPERATOR", "STANDBY"),
            ((stop(), loss), "CANCELLED", "OPERATOR", "LINK_LOST"),
            ((stop("LOCK_STOP"), loss), "ABORTED", "OPERATOR", "STOP_LOCKED"),
            ((Obstacle(), stop()), "ABORTED", "OBSTACLE", "BLOCKED"),
            ((Obstacle(), stop(), loss), "ABORTED", "OBSTACLE", "LINK_LOST"),
            ((Fault("MOTOR"), stop("LOCK_STOP"), loss), "ABORTED", "MOTOR", "FAULT"),
            ((loss,), "CANCELLED", INVALID, "LINK_LOST"),
        ):
            for reverse in (False, True):
                with self.subTest(other=other, reverse=reverse):
                    g = Trial()
                    g.active()
                    events = (missing(g.start(), "mission_id"), *other, g.sample())
                    r = self.stop_cycle(g, *(events[::-1] if reverse else events), reason=reason)
                    self.assertIn("BAD_PAYLOAD", [a.reason for a in r.acks])
                    if stop() in other or stop("LOCK_STOP") in other:
                        self.assertEqual(g.s.last_command_id, "stop")
                        self.assertEqual([a.command_id for a in r.acks if a.result == "ACCEPTED"], ["stop"])
                    if loss in other:
                        self.assertIn("LINK_LOST", g.s.inhibits)
                    if Obstacle() in other:
                        self.assertIn("BLOCKED", g.s.inhibits)
                    if stop("LOCK_STOP") in other:
                        self.assertTrue(r.lock_write.locked)
                    self.confirm(g, target, (kind, reason))

    def test_blockage_record_survives_rejected_stop(self):
        g = Trial()
        g.local()
        r = self.stop_cycle(g, stop("INVALID"), g.sample(state="blocked"), reason="COLLISION_UNSAFE")
        self.assertEqual([a.reason for a in r.acks], ["BAD_PAYLOAD"])
        self.assertEqual(sum(e.type == "SEGMENT_BLOCKED" for e in r.records), 1)
        self.confirm(g, "LINK_LOST", ("ABORTED", "COLLISION_UNSAFE"))

    def test_missed_stop_response_cannot_restore_follow_line(self):
        g = Trial()
        g.follow()
        r = self.stop_cycle(g, stop("INVALID"))
        result = g.step(r.stop.deadline_ms, StopReply(r.stop.stop_id, "stop_returned"))
        self.assertEqual((g.s.state, g.s.motor_output), ("FAULT", "UNKNOWN"))
        self.assertIn("STOP_UNCONFIRMED", [a.reason for a in result.acks])
        self.assertFalse(any(g.drive.motor.pwm))
