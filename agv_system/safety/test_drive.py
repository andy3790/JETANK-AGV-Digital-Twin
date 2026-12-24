"""Virtual control tests. No hardware, sockets or network operations."""

from dataclasses import asdict, replace
import tempfile
import unittest

from agv_system.control import (
    ChecksPassed, Connected, Disconnected, Fault, Message, Observation,
    StopReply, ViewFrame,
)
from agv_system.storage import AGVStore

from .drive import SafetyDrive, SegmentBlocked
from .fixture import verified
from .trials import SEGMENT, Trial, stop
from .verify import CASES, audit, exercise


class Guards(unittest.TestCase):
    def zero(self, g):
        self.assertIsNone(g.r.permit)
        self.assertFalse(any(g.drive.motor.pwm))
        self.assertIsNone(g.drive.motor.until_ms)

    def test_no_operational_or_unchecked_profile(self):
        self.assertEqual(SafetyDrive("B").status.capabilities, ())
        ok = verified(SEGMENT)
        for profile in (None, replace(ok, boot_id="previous"),
                        *(replace(ok, **{key: False}) for key in asdict(ok) if key.endswith("_checked"))):
            with self.subTest(profile=profile):
                g = Trial(profile=profile)
                self.assertNotIn("TO_CHECKPOINT", g.s.capabilities)
                self.assertEqual(g.s.collision_state, "NOT_AVAILABLE")
                self.assertEqual(g.step(110, g.start()).acks[-1].reason, "UNSUPPORTED_CAPABILITY")
                self.zero(g)
        for v in (0, None, -1, 900, True):
            with self.assertRaises(ValueError):
                Trial(profile=verified(replace(SEGMENT, braking_ms=v)))

    def test_excess_or_changed_approval(self):
        g = Trial()
        for field, value in dict(run_id="B", mission_id="M2", map_version="v2", segment_id="Y-Z",
                                 checkpoint_id="Z", profile_id="fast", max_pwm=.26,
                                 max_silence_ms=901, mission_timeout_ms=3001, task="FOLLOW_LINE").items():
            r = g.step(105, g.start(**{field: value}))
            self.assertEqual(r.acks[-1].result, "REJECTED", field)
            self.assertIsNone(g.drive.leg)
            self.zero(g)
        g.active()
        old = g.r.permit
        self.assertEqual(g.step(186, g.start()).acks[-1].result, "REJECTED")
        self.assertEqual(g.step(187, g.request).acks[-1].result, "APPLIED")
        self.assertEqual(old, g.r.permit)
        self.assertIsNone(g.drive.output)
        self.assertEqual(g.step(188, replace(g.request, payload={**g.request.payload,
                         "segment_id": "Y-Z"})).acks[-1].reason, "ID_CONFLICT")
        self.assertEqual(g.drive.leg.segment_id, "X-Y")

    def test_manual_loss_and_sample_expiry(self):
        for lost in (True, False):
            g = Trial(mode="MANUAL")
            for t, seq in ((150, 1), (200, 2)):
                g.step(t, ViewFrame("B", seq, t))
                g.step(t, Message("cmd/manual", dict(**g.link(), run_id="A", seq=seq,
                       drive_epoch=g.s.drive_epoch, view_frame_id=seq, deadman=seq == 2,
                       throttle=0. if seq == 1 else .5, steering=0.)))
            self.assertTrue(any(g.drive.motor.pwm))
            self.assertEqual(g.drive.motor.until_ms, 350)
            if lost:
                g.lose()
            else:
                g.step(350)
            self.zero(g)
            g.reply()
            self.assertFalse(g.s.manual_armed)
            self.assertEqual(g.s.state, "LINK_LOST" if lost else "MANUAL_READY")

    def test_loss_in_acquire_and_follow(self):
        for follow in (False, True):
            g = Trial()
            if follow:
                g.follow()
                self.assertEqual(g.s.loss_policy, "STOP")
                self.assertTrue(any(g.drive.motor.pwm))
            else:
                g.step(110, g.start())
                g.step(135, g.sample())
                self.zero(g)
            g.lose()
            self.assertEqual(g.s.state, "STOPPING")
            self.zero(g)
            self.assertEqual(g.reply().status.state, "LINK_LOST")

    def test_echo_deadline_includes_detection_and_no_gap_restart(self):
        g = Trial()
        g.active()
        for t in (280, 380, 480, 549):
            g.step(t, g.sample(dt=t-g.t))
        self.assertEqual(g.drive.motor.until_ms, 550)
        r = g.step(550, g.sample(dt=1), Message("link/echo", g.link()))
        self.zero(g)
        self.assertFalse(any(e.type == "AUTO_LOCAL" for e in r.records))
        self.assertIn("ECHO_TIMEOUT", {e.reason for e in r.records})

    def test_earlier_mission_deadline_and_new_echo_tick(self):
        for mission, expected in ((420, 460), (3000, 990)):
            g = Trial()
            g.active(mission_timeout_ms=mission)
            g.step(210, Message("link/echo", g.link()))  # last issued at 160
            g.step(215, g.request)
            g.lose()
            g.reconnect()
            while g.t+50 < expected:
                g.step(g.t+50, g.sample(dt=50))
                self.assertEqual(g.t+g.s.remaining_local_ms, expected)
                self.assertLessEqual(g.drive.motor.until_ms, expected)
            self.assertEqual(g.drive.motor.until_ms, expected)
            g.step(expected, g.sample(dt=expected-g.t))
            self.zero(g)

    def test_epoch_and_capture_must_be_fresh(self):
        for field in ("old_fix", "prior_ego", "stale", "future", "duplicate", "raw", "multiple"):
            with self.subTest(field=field):
                g = Trial()
                g.active()
                old = g.drive.leg
                g.lose()
                sample = g.sample()
                if field == "old_fix":
                    sample = replace(sample, fix=replace(sample.fix, leg=old))
                elif field == "prior_ego":
                    sample = replace(sample, passage=replace(sample.passage, leg=old))
                elif field == "stale":
                    sample = g.sample(dt=0)
                elif field == "future":
                    sample = g.sample(dt=26)
                elif field == "duplicate":
                    g.step(215, sample)
                elif field == "raw":
                    sample = Observation("B", "A", "M", g.s.drive_epoch, 215, 215, True,
                                         True, "CLEAR", True, "Y")
                extra = (sample,) if field == "multiple" else ()
                g.step(g.t+25, sample, *extra)
                self.zero(g)
                self.assertIsNotNone(g.r.stop)

    def test_fault_or_stop_wins_over_loss(self):
        for hazard in (stop(), stop("LOCK_STOP"), Fault("MOTOR")):
            for reverse in (False, True):
                g = Trial()
                g.active()
                events = (hazard, Disconnected("C"), g.sample())
                r = g.step(g.t+25, *(events[::-1] if reverse else events))
                self.zero(g)
                self.assertNotIn("AUTO_LOCAL", {e.type for e in r.records})
                self.assertIn("LINK_LOST", g.s.inhibits)

    def test_late_inference_cannot_buy_another_camera_period(self):
        g = Trial()
        g.local()
        g.step(380, g.sample(dt=1))  # captured at 216 ms, returned at 380 ms
        self.assertEqual(g.drive.motor.until_ms, 416)
        g.step(415)
        self.assertIsNone(g.drive.output)
        g.step(416)
        self.assertEqual(g.s.collision_state, "STALE")
        self.zero(g)

    def test_slow_before_loss_does_not_resume_at_cruise_or_inherit_hits(self):
        g = Trial()
        g.active()
        for y in (85, 100, 115):
            g.step(g.t+25, g.sample(y=y))
        self.assertEqual(g.drive.motor.pwm, (.1, .1))
        g.lose()
        self.zero(g)
        g.step(g.t+25, g.sample(y=125))
        self.assertEqual(g.drive.motor.pwm, (.1, .1))
        g.step(g.t+25, g.sample(y=145))
        self.assertEqual(g.drive.decision.reason, "TOO_LATE")
        self.zero(g)
        self.assertFalse(any(e.type == "COMPLETED" for e in g.reply().records))

    def test_obstacle_while_online_remains_blocked(self):
        g = Trial()
        g.active()
        old = g.sample()
        g.step(g.t+25, g.sample(state="blocked"))
        self.zero(g)
        self.assertEqual(g.reply().status.state, "BLOCKED")
        for _ in range(3):
            g.step(g.t+25, old, g.request)
            self.zero(g)
            self.assertEqual(g.s.state, "BLOCKED")

    def test_no_implicit_recovery(self):
        g = Trial()
        g.local()
        g.step(g.t+25, g.sample(state="blocked"))
        g.reply()
        g.step(g.t+1, Connected("C2"))
        g.sid = "S2"
        g.step(g.t+1, g.cmd("CLAIM"))
        g.step(g.t+1, Message("link/echo", g.link()))
        self.assertEqual(g.step(g.t+1, g.cmd("RESET")).acks[-1].reason, "CHECK_REQUIRED")
        g.step(g.t+1, ChecksPassed(), g.cmd("RESET"))
        self.assertEqual(g.s.state, "STANDBY")
        g.step(g.t+1, g.cmd("SET_MODE", mode="AUTO", run_id="A"))
        g.reply()
        self.assertEqual(g.step(g.t+1, g.start()).acks[-1].reason, "ID_CONFLICT")
        self.zero(g)

    def test_stop_identity_and_failure(self):
        for reply in ("failed", "timeout", "ok", "cancel"):
            g = Trial()
            g.local()
            g.approach()
            self.zero(g)
            req = g.r.stop
            self.assertFalse(any(e.type == "COMPLETED" for e in g.r.records))
            g.step(g.t+1, StopReply("old", "stop_returned"), StopReply(req.stop_id, "already_stopped"))
            self.assertEqual(g.r.stop, req)
            if reply == "cancel":
                g.step(g.t+1, stop(), StopReply(req.stop_id, "stop_returned"))
            elif reply == "failed":
                g.step(g.t+1, StopReply(req.stop_id, "failed"))
            else:
                g.reply(299 if reply == "timeout" else 1)
            self.zero(g)
            self.assertEqual(any(e.type == "COMPLETED" for e in g.r.records), reply == "ok")
            if reply in ("failed", "timeout"):
                self.assertEqual(g.s.state, "FAULT")
                self.assertEqual(g.s.motor_output, "UNKNOWN")

    def test_late_confirmation_not_completed(self):
        g = Trial()
        g.local(mission_timeout_ms=400)
        g.approach()
        self.assertEqual(g.drive.decision.phase, "REQUEST_STOP")
        g.reply(510-g.t)
        self.assertIn(("ABORTED", "ARRIVAL_TIMEOUT"), {(e.type, e.reason) for e in g.r.records})
        self.zero(g)

    def test_intermediate_checkpoint(self):
        g = Trial(profile=verified(replace(SEGMENT, is_destination=False)))
        g.local()
        g.approach()
        g.reply()
        self.assertIn(("ABORTED", "CHECKPOINT_REACHED"), {(e.type, e.reason) for e in g.r.records})
        self.assertEqual(g.s.state, "LINK_LOST")
        self.zero(g)

    def test_wrong_or_early_stop_or_change_of_direction(self):
        for condition in ("late", "different", "direction", "missing", "map"):
            g = Trial()
            g.local()
            sample = g.sample(y=145 if condition == "late" else 80,
                              target="Z" if condition == "different" else "Y")
            if condition in ("direction", "map"):
                change = dict(direction="reverse") if condition == "direction" else dict(map_version="v2")
                sample = replace(sample, fix=replace(sample.fix, leg=replace(g.drive.leg, **change)))
            elif condition == "missing":
                sample = replace(sample, fix=None)
            g.step(g.t+25, sample)
            self.assertEqual(g.drive.decision.phase, "ABORT")
            self.zero(g)

    def test_blockage_event_and_interrupted_run_persist(self):
        with tempfile.TemporaryDirectory() as root:
            with AGVStore(root, create=True) as store:
                g = Trial(store=store)
                g.local()
                leg = g.drive.leg
                g.step(g.t+25, g.sample(state="blocked"))
                event, = [e for e in g.r.records if isinstance(e, SegmentBlocked)]
                for key in asdict(leg):
                    self.assertEqual(getattr(event, key), getattr(leg, key))
                self.assertEqual(event.type, "SEGMENT_BLOCKED")
                self.assertEqual(store.record(event), store.record(event))
                self.assertEqual(g.s.collision_state, "BLOCKED")
                self.zero(g)
                g.reply()
                self.assertFalse(any(isinstance(e, SegmentBlocked) for e in g.r.records))
            with AGVStore(root) as store:
                drive = SafetyDrive("NEW", mock_max_pwm=.35, profile=verified(SEGMENT))
                r = drive.step(0, store.boot_report("NEW", checks_ok=True, zero_confirmed=True))
                self.assertIn(("INTERRUPTED", "A"), {(e.type, e.run_id) for e in r.records})
                for event in r.records:
                    store.record(event)
                self.assertIsNone(r.permit)
                self.assertNotIn("TO_CHECKPOINT", r.status.capabilities)

    def test_repeated_traces_and_negative_controls(self):
        for case in CASES:
            with self.subTest(case=case):
                audit(case, exercise(case))
        for defect in ("held", "deadline", "mission", "restart"):
            trace = exercise("arrival")
            loss = next(c for c in trace if "Disconnected" in c["inputs"])
            if defect == "held":
                loss["pwm"] = (.2, .2)
            elif defect == "deadline":
                loss["result"]["status"]["remaining_local_ms"] += 1
            elif defect == "mission":
                trace[-1]["result"]["records"] = (dict(type="ACQUIRING", reason="NEW"),)
            else:
                trace[-1]["pwm"] = (.2, .2)
            with self.assertRaises(AssertionError):
                audit("arrival", trace)
