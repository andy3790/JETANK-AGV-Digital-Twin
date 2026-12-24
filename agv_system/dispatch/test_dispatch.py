"""In-process 4B + 3A + 7A + 5B + 6B contract tests, virtual time and store stats."""

from dataclasses import replace
import unittest

from agv_system.dispatch import Panel, Simulation, destination_action
from agv_system.navigation import BlockEvent, Rejected


class PanelCase(unittest.TestCase):
    def setUp(self):
        self.ms = 0
        self.panel = Panel(clock=lambda: self.ms)
        self.sim = Simulation(self.panel, "boot")
        self.addCleanup(self.cleanup_sim)
        self.key = self.panel.open_screen()
        self.panel.action(self.key, dict(op="FOCUS", focus=1, active=True))
        self.tick(10)
        self.post("CLAIM")
        self.tick(12)
        self.post("OPEN_RUN")
        self.tick(14)
        self.ready()
        self.d = self.sim.dispatch

    def cleanup_sim(self):
        self.sim.close()
        self.assertFalse(any(self.sim.motor.pwm))
        self.assertEqual(self.sim.audit.duplicates, 0)
        self.assertEqual(self.sim.audit.unapproved, 0)

    def read(self):
        return self.panel.snapshot(self.key)

    def tick(self, count=1):
        for _ in range(count):
            self.ms += 25
            s = self.sim.runner.status
            self.sim.pump(stats=dict(active_run_id=s.run_id, can_open_run=not s.run_id))
            self.sim.runner.wait_inference()
            self.panel.storage_status(self.panel.storage_context(),
                                      dict(reconciled=True, can_open_run=not s.run_id),
                                      opened=bool(s.run_id))
            v = self.read()
            if self.ms % 100 == 0 and v["owner"] and v["seen"]:
                self.panel.action(self.key, dict(op="ECHO", focus=1, seen=v["seen"]))

    def action(self, op, target="stop-B", **extra):
        v = self.read()
        data = destination_action(target, focus=1, seen=v["seen"],
                                  token=(v.get("dispatch") or {}).get("token"))
        return dict(data, op=op, **extra)

    def post(self, op, target="stop-B", **extra):
        return self.panel.action(self.key, self.action(op, target, **extra))

    def ready(self):
        self.post("SET_MODE", mode="AUTO")
        self.tick(6)
        self.assertEqual(self.sim.runner.status.state, "AUTO_READY")

    def launch(self, obstacle=False):
        self.post("DESTINATION")
        self.post("APPROVE")
        self.post("START", obstacle=obstacle)
        self.tick(12)
        self.assertTrue(any(self.sim.motor.pwm))


class DispatchTests(PanelCase):
    def test_twin_suggestion_never_sends_a_command_or_changes_preview(self):
        with self.assertRaisesRegex(Rejected, "RUN_OR_MAP_CHANGED"):
            self.panel.request_destination(replace(self.d.run, map_version="v2"), "stop-B")
        self.assertFalse(self.panel.request_destination(self.d.run, "stop-K")["approved"])
        self.tick(20)
        self.assertEqual(self.read()["suggestion"], "stop-K")
        self.assertEqual(self.d.phase, "IDLE")
        self.assertIsNone(self.d.route)
        self.post("DESTINATION")
        with self.assertRaisesRegex(Rejected, "BUSY"):
            self.panel.request_destination(self.d.run, "stop-K")
        self.assertIsNone(self.read()["suggestion"])
        self.assertEqual(self.d.route["stop_id"], "stop-B")
        self.assertFalse(self.sim.audit.missions)

    def test_no_replan_on_disconnect_even_with_stop_reply(self):
        self.launch(True)
        for _ in range(20):
            self.tick()
            if self.d.phase != "RUNNING":
                break
        self.assertEqual(self.d.phase, "STOPPING")
        self.assertIsNone(self.d.outcome)
        self.sim.disconnect()
        self.tick(12)
        self.assertEqual(self.d.phase, "ABORTED")
        self.assertTrue(self.d.outcome.zero_confirmed)
        self.assertIsNone(self.d.route)
        self.assertEqual(len(self.sim.audit.missions), 1)

    def test_map_revision_change_in_motion(self):
        self.launch()
        self.sim.graph.block(BlockEvent(self.d.run, "JB", 1, True))
        self.tick(4)
        self.assertEqual(self.d.reason, "MAP_CHANGED")
        self.assertFalse(any(self.sim.motor.pwm))
        self.assertTrue(self.d.outcome.zero_confirmed)

    def test_stop_reply_alone_cannot_confirm_wrong_destination(self):
        self.launch()
        for _ in range(100):
            self.tick()
            if self.d.phase == "WAIT_FIX":
                break
        self.assertEqual(self.d.phase, "WAIT_FIX")
        self.assertEqual(self.d.outcome.type, "COMPLETED")
        self.sim.scene.node = "K"
        self.tick(4)
        self.assertEqual(self.d.reason, "STOP_MISMATCH")
        self.assertEqual(self.d.phase, "ABORTED")

    def test_stop_overlap_with_block(self):
        self.launch(True)
        self.tick(11)
        self.post("STOP")
        self.tick(10)
        self.assertEqual(self.d.phase, "CANCELLED")
        self.assertEqual(self.read()["blocked"], ["JB"])
        self.assertFalse(any(self.sim.motor.pwm))
        self.assertEqual(len(self.sim.audit.missions), 1)

    def test_arrival_and_gate(self):
        with self.assertRaisesRegex(Rejected, "APPROVAL_REQUIRED"):
            self.post("START")
        route = self.post("DESTINATION")["preview"]
        self.assertEqual([e["segment_id"] for e in route["segments"]], ["JB"])
        route["segments"][0]["stop_id"] = "tampered"
        self.tick(25)
        self.assertEqual(self.sim.audit.nonzero, 0)
        self.post("APPROVE")
        self.tick(25)
        self.assertEqual(self.sim.audit.nonzero, 0)
        self.post("START")
        self.tick(115)
        self.assertEqual(self.d.phase, "ARRIVED")
        self.assertEqual(self.d.outcome.plan.stop_id, "stop-B")
        self.assertEqual(self.d.outcome.physical_stop, "UNKNOWN")
        self.assertTrue(self.d.outcome.zero_confirmed)
        self.assertGreater(self.sim.audit.nonzero, 0)
        self.assertEqual(len(self.sim.audit.missions), 1)

    def test_detour_requires_stop_reset_and_fresh_permission_per_leg(self):
        self.launch(True)
        self.tick(24)
        self.assertEqual(self.d.phase, "ALTERNATIVE")
        self.assertEqual(self.read()["blocked"], ["JB"])
        self.assertEqual([e["segment_id"] for e in self.d.route["segments"]], ["JK", "KB"])
        self.assertTrue(self.d.outcome.zero_confirmed)
        self.assertEqual(self.sim.runner.status.state, "BLOCKED")
        self.post("RESET")
        self.tick(5)
        self.ready()
        with self.assertRaisesRegex(Rejected, "APPROVAL_REQUIRED"):
            self.post("START")
        self.assertEqual(len(self.sim.audit.missions), 1)
        self.launch()
        self.tick(100)
        self.assertEqual(self.d.phase, "LEG_COMPLETE")
        self.assertEqual(self.d.outcome.plan.stop_id, "stop-K")
        self.assertEqual(len(self.sim.audit.missions), 2)
        self.ready()
        self.launch()
        self.tick(100)
        self.assertEqual(self.d.phase, "ARRIVED")
        self.assertEqual(self.d.plan.leg.segment_id, "KB")
        self.assertEqual(len(self.sim.audit.missions), 3)

    def test_wrong_start_direction_stale_unknown_and_moved_fix(self):
        correct = self.sim.fix
        for change, reason in [
            (dict(node_id="missing"), "UNCERTAIN_POSITION"),
            (dict(confirmed=False), "UNCERTAIN_POSITION"),
            (dict(direction="reverse"), "UNREACHABLE"),
            (dict(approach="other"), "UNREACHABLE"),
            (dict(node_id="B"), "ALREADY_AT_STOP"),
            (dict(capture_ms=self.sim.clock() - 200), "STALE_FIX"),
        ]:
            with self.subTest(change=change):
                self.sim.fix = replace(self.sim.fix, **change)
                with self.assertRaisesRegex(Rejected, reason):
                    self.post("DESTINATION")
                self.tick(3)
        self.post("DESTINATION")
        self.tick(3)
        self.sim.fix = replace(self.sim.fix, node_id="K")
        with self.assertRaisesRegex(Rejected, "PREVIEW_CHANGED"):
            self.post("APPROVE")
        self.assertEqual(self.d.phase, "ABORTED")
        self.assertEqual(self.sim.audit.nonzero, 0)
        self.assertEqual(self.sim.fix.run, correct.run)

    def test_map_change_before_approval_and_start(self):
        self.post("DESTINATION")
        self.sim.fix = replace(self.sim.fix, run=replace(self.d.run, map_version="v2"))
        with self.assertRaisesRegex(Rejected, "FIX_MISMATCH"):
            self.post("APPROVE")
        self.tick(3)
        self.post("DESTINATION")
        self.post("APPROVE")
        changed = replace(self.sim.runner.status, map_version="v2")
        with self.assertRaisesRegex(Rejected, "RUN_OR_MAP_CHANGED"):
            self.d.queue_start(self.d.request, changed, self.sim.fix, self.sim.clock(), self.fail)
        self.post("DESTINATION")
        self.post("APPROVE")
        self.post("START")
        self.sim.graph.block(BlockEvent(self.d.run, "JB", 1, True))
        self.tick(12)
        self.assertEqual(self.d.phase, "ABORTED")
        self.assertEqual(self.sim.audit.nonzero, 0)
        self.assertFalse(self.sim.audit.missions)

    def test_no_connection_left_after_block(self):
        self.sim.graph.block(BlockEvent(self.d.run, "JK", 1, True))
        self.launch(True)
        self.tick(28)
        self.assertEqual((self.d.phase, self.d.reason), ("ABORTED", "UNREACHABLE"))
        self.assertIsNone(self.d.route)
        self.assertEqual(sorted(self.read()["blocked"]), ["JB", "JK"])
        self.assertFalse(any(self.sim.motor.pwm))

    def test_duplicate_click_all_stages_and_no_replacement(self):
        for op in ["DESTINATION", "APPROVE", "START"]:
            message = self.action(op)
            self.panel.action(self.key, message)
            with self.assertRaisesRegex(Rejected, "STALE_ACTION"):
                self.panel.action(self.key, message)
            if op != "START":
                with self.assertRaisesRegex(Rejected, "BUSY"):
                    self.post("DESTINATION", "stop-K")
        self.tick(25)
        with self.assertRaises((PermissionError, Rejected)):
            self.post("DESTINATION", "stop-K")
        self.tick(100)
        self.assertEqual(self.d.phase, "ARRIVED")
        self.assertEqual(len(self.sim.audit.missions), 1)
        self.assertEqual(self.sim.audit.duplicates, 0)

    def test_stop_mid_leg_and_queued_start(self):
        self.post("DESTINATION")
        self.post("APPROVE")
        self.post("START")
        self.post("STOP")
        self.tick(8)
        self.assertFalse(self.sim.audit.missions)
        self.ready()
        self.launch()
        cid = self.post("STOP")["id"]
        self.tick(6)
        self.assertEqual(self.d.phase, "CANCELLED")
        self.assertEqual(self.d.outcome.type, "CANCELLED")
        self.assertIn(cid, self.read()["stop_confirmed"])
        self.assertEqual(self.sim.runner.status.run_id, self.d.run.run_id)
        self.assertFalse(any(self.sim.motor.pwm))
        self.tick(100)
        self.assertEqual(len(self.sim.audit.missions), 1)

    def test_lost_link_after_obstacle_no_replan_or_restart(self):
        self.launch(True)
        self.sim.motor.auto_reply = False
        self.tick(16)
        self.assertEqual(self.d.phase, "STOPPING")
        self.assertEqual(self.read()["blocked"], ["JB"])
        event = self.d.blocked
        self.assertFalse(self.d.accept_block(event, self.sim.clock()))
        self.sim.disconnect()
        self.tick(16)
        self.assertEqual(self.d.reason, "STOP_UNCONFIRMED")
        self.assertFalse(self.read()["current"])
        with self.assertRaises((PermissionError, Rejected)):
            self.post("DESTINATION")
        self.sim.connect()
        self.tick(14)
        self.assertFalse(self.read()["owner"])
        self.assertEqual(len(self.sim.audit.missions), 1)
        self.assertNotEqual(self.d.phase, "ALTERNATIVE")

    def test_disconnect_with_approval_and_during_motion(self):
        self.post("DESTINATION")
        self.post("APPROVE")
        self.sim.disconnect()
        self.assertEqual(self.d.reason, "OFFLINE")
        self.sim.connect()
        self.tick(10)
        self.post("CLAIM")
        self.tick(10)
        self.post("RESET")
        self.tick(6)
        self.ready()
        with self.assertRaisesRegex(Rejected, "APPROVAL_REQUIRED"):
            self.post("START")
        self.launch()
        self.sim.disconnect()
        self.tick(20)
        self.assertFalse(any(self.sim.motor.pwm))
        self.assertEqual(self.d.phase, "ABORTED")
        self.assertEqual(self.sim.runner.status.state, "LINK_LOST")

    def test_authority_capabilities_and_raw_start(self):
        other = self.panel.open_screen()
        self.panel.action(other, dict(op="FOCUS", active=True, focus=1))
        with self.assertRaises(PermissionError):
            self.panel.action(other, self.action("DESTINATION"))
        with self.assertRaisesRegex(Rejected, "UNSUPPORTED_ACTION"):
            self.post("START_AUTO")
        profile = self.d.capabilities
        self.d.capabilities = replace(profile, move_to_area=False)
        with self.assertRaisesRegex(Rejected, "UNSUPPORTED_CAPABILITY"):
            self.post("DESTINATION")
        self.d.capabilities = replace(profile, turns=frozenset())
        with self.assertRaisesRegex(Rejected, "UNREACHABLE"):
            self.post("DESTINATION")
        self.d.capabilities = profile
        self.post("DESTINATION")
        self.post("APPROVE")
        self.d.capabilities = replace(profile, max_pwm=.1)
        with self.assertRaisesRegex(Rejected, "CAPABILITIES_CHANGED"):
            self.post("START")
        self.assertFalse(self.sim.audit.missions)

    def test_wrong_block_context_ignored(self):
        self.launch()
        event = self.sim.scene.obstacle(self.d.plan, self.sim.clock(), self.sim.runner.status.state_rev)
        for field in ("run_id", "mission_id", "direction", "boot_id", "environment_id",
                      "segment_id", "map_version", "checkpoint_id", "drive_epoch"):
            with self.assertRaisesRegex(Rejected, "BLOCK_MISMATCH"):
                self.d.accept_block(replace(event, **{field: "other"}), self.sim.clock())
        with self.assertRaisesRegex(Rejected, "STALE_BLOCK"):
            self.d.accept_block(event, event.capture_ms + 200)
        self.assertEqual(self.read()["blocked"], [])
        self.post("STOP")
        self.tick(5)
