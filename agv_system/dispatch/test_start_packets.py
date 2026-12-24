"""Intercept real 4B starts before 3A delivery, independently of GUI click tokens."""

from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory

from agv_system.console.demo import drain
from agv_system.control import LockResult, Obstacle
from agv_system.dispatch.starts import HISTORY
from agv_system.dispatch.test_dispatch import PanelCase
from agv_system.storage import AGVStore
from agv_system.transport import Packet, SERVER


def changed(packet, **fields):
    return Packet.make(packet.name, packet.read(SERVER) | fields)


class StartPackets(PanelCase):
    def issue(self, target="stop-B"):
        self.post("DESTINATION", target)
        self.post("APPROVE", target)
        cid = self.post("START", target)["id"]
        saved = []
        for packet in self.panel.outgoing():
            if packet.name == "cmd/control" and packet.read(SERVER)["command_id"] == cid:
                saved.append(packet)
            else:
                self.assertTrue(self.sim.edge.receive(packet))
        packet, = saved
        self.assertEqual(packet.read(SERVER)["op"], "START_AUTO")
        return packet

    def deliver(self, *packets, events=()):
        for packet in packets:
            self.assertTrue(self.sim.edge.receive(packet))
        return self.sim.pump(*events)

    def accepted(self, target="stop-B"):
        packet = self.issue(target)
        result = self.deliver(packet)
        self.assertEqual(result.status.state, "AUTO_ACQUIRE")
        self.assertEqual(result.acks[0].result, "ACCEPTED")
        return packet

    def active(self, target="stop-B"):
        packet = self.accepted(target)
        self.tick(13)
        self.assertEqual(self.sim.runner.status.state, "AUTO_ACTIVE")
        self.assertTrue(any(self.sim.motor.pwm))
        return packet

    def replay(self, packet, expected):
        cid = packet.read(SERVER)["command_id"]
        ack = self.panel.control.acks[cid].copy()
        self.assertEqual(ack["result"], expected)
        s, phase = self.sim.runner.status, self.d.phase
        before = self.sim.pump()
        count = self.sim.audit.nonzero
        result = self.deliver(packet)
        self.assertEqual(result.status, s)
        self.assertEqual(self.d.phase, phase)
        self.assertEqual([asdict(a) for a in result.acks if a.command_id == cid], [ack])
        self.assertEqual(result.permit, before.permit)
        self.assertIsNone(result.stop)
        self.assertFalse(result.records)
        self.assertEqual(self.sim.audit.nonzero, count)

    def test_same_batch(self):
        packet = self.issue()
        result = self.deliver(packet, packet)
        self.assertEqual(result.status.state, "AUTO_ACQUIRE", result.acks)
        self.assertEqual([a.result for a in result.acks], ["ACCEPTED", "ACCEPTED"])
        self.assertEqual(result.acks[0], result.acks[1])
        self.tick(110)
        self.assertEqual(self.d.phase, "ARRIVED")
        self.assertEqual(len(self.sim.audit.missions), 1)

    def test_retry_during_acquisition(self):
        packet = self.accepted()
        self.replay(packet, "ACCEPTED")
        self.tick(110)
        self.assertEqual(self.d.phase, "ARRIVED")

    def test_retry_during_motion(self):
        packet = self.active()
        self.replay(packet, "APPLIED")
        self.tick(100)
        self.assertEqual(self.d.phase, "ARRIVED")
        self.assertEqual(len(self.sim.audit.missions), 1)

    def test_retry_after_arrival(self):
        packet = self.active()
        self.tick(100)
        self.assertEqual(self.d.phase, "ARRIVED")
        self.replay(packet, "APPLIED")

    def test_retry_on_arrival_stop_reply(self):
        packet = self.active()
        for _ in range(100):
            self.tick()
            if self.d.phase == "STOPPING":
                break
        self.assertEqual(self.d.phase, "STOPPING")
        result = self.deliver(packet)
        self.assertFalse(any(self.sim.motor.pwm))
        self.assertIn((packet.read(SERVER)["command_id"], "APPLIED"),
                      [(a.command_id, a.result) for a in result.acks])
        self.tick(5)
        self.assertEqual(self.d.phase, "ARRIVED")
        self.assertEqual(self.sim.audit.total, 1)

    def test_retry_after_cancel(self):
        packet = self.accepted()
        self.post("STOP")
        self.tick(6)
        self.assertEqual(self.d.phase, "CANCELLED")
        self.replay(packet, "ABORTED")
        self.assertFalse(self.sim.audit.nonzero)

    def test_old_packet_during_next_mission(self):
        old = self.active("stop-K")
        self.tick(100)
        self.assertEqual(self.d.phase, "ARRIVED")
        self.ready()
        current = self.active()
        self.replay(old, "APPLIED")
        self.replay(current, "APPLIED")
        self.tick(100)
        self.assertEqual(self.d.phase, "ARRIVED")
        self.assertEqual(len(self.sim.audit.missions), 2)

    def test_changed_mission_first_delivery(self):
        packet = self.issue()
        forged = changed(packet, mission_id="unapproved")
        result = self.deliver(forged)
        self.tick(110)
        self.assertEqual(len(self.sim.audit.missions), 0, (self.d.phase, self.read()["audit"]))
        self.assertEqual(self.sim.audit.nonzero, 0)
        self.assertEqual([a.reason for a in result.acks], ["ID_CONFLICT"])
        self.assertEqual(self.d.phase, "ABORTED")
        entry, = [r for r in result.records if r.type == "START_REJECTED"]
        self.assertEqual(entry.reason, "ID_CONFLICT")
        self.assertEqual(entry.command_id, packet.read(SERVER)["command_id"])
        self.assertEqual(entry.mission_id, "unapproved")
        self.assertEqual(entry.expected_mission_id, packet.read(SERVER)["mission_id"])
        self.assertNotIn("unapproved", self.sim.audit.starts)
        self.assertEqual(self.read()["audit"]["rejected"], 1)
        for replay in (packet, forged):
            denied = self.deliver(replay)
            self.assertEqual(denied.acks[0].result, "REJECTED")
        self.tick(12)
        self.assertFalse(self.sim.audit.missions)
        self.assertEqual(self.sim.audit.nonzero, 0)

    def test_changed_context_and_parameters(self):
        for field, value in dict(boot_id="other", connection_id="other", session_id="other",
                                 run_id="other", tick_id=1, expected_rev=0, max_pwm=.1,
                                 loss_policy="other", task="MOVE_TO_AREA").items():
            with self.subTest(field=field):
                packet = self.issue()
                result = self.deliver(changed(packet, **{field: value}))
                self.assertEqual(self.d.phase, "ABORTED")
                self.assertEqual([a.reason for a in result.acks], ["ID_CONFLICT"])
                self.assertIsNone(result.stop)
                self.assertFalse(self.sim.audit.missions)
                self.assertEqual(self.sim.audit.nonzero, 0)
                self.tick(2)

    def test_rejection_survives_4a_store(self):
        packet = self.issue()
        self.deliver(changed(packet, mission_id="unapproved"))
        with TemporaryDirectory() as root, AGVStore(Path(root) / "agv", create=True) as store:
            store.boot_report(self.sim.boot, checks_ok=True, zero_confirmed=True)
            for record in drain(self.sim.records):
                store.record(record)
            batch = store.next_batch(self.d.run.run_id)
            entry, = [i["payload"] for i in batch["items"] if i["kind"] == "START_REJECTED"]
            self.assertEqual(entry["command_id"], packet.read(SERVER)["command_id"])
            self.assertEqual(entry["expected_mission_id"], packet.read(SERVER)["mission_id"])
            self.assertEqual(entry["mission_id"], "unapproved")
            self.assertEqual(entry["reason"], "ID_CONFLICT")
            self.assertNotIn("session_id", entry)
            self.assertNotIn("ACQUIRING", [i["kind"] for i in batch["items"]])

    def test_conflict_after_acceptance_preserves_original(self):
        packet = self.accepted()
        for expected in ("ACCEPTED", "APPLIED"):
            result = self.deliver(changed(packet, mission_id="other"))
            self.assertIsNone(result.stop)
            self.assertEqual([a.reason for a in result.acks], ["ID_CONFLICT"])
            self.replay(packet, expected)
            self.tick(13)
        self.tick(100)
        self.assertEqual(self.d.phase, "ARRIVED")
        self.assertEqual(len(self.sim.audit.missions), 1)

    def test_retry_with_real_stop(self):
        packet = self.active()
        self.post("STOP")
        result = self.deliver(packet)
        self.assertIsNotNone(result.stop)
        self.assertFalse(any(self.sim.motor.pwm))
        self.tick(3)
        self.assertEqual(self.d.phase, "CANCELLED")

    def test_retry_with_lock_stop(self):
        packet = self.active()
        lock = Packet.make("cmd/stop", dict(op="LOCK_STOP", command_id="lock", reason="TEST"))
        result = self.deliver(packet, lock)
        self.assertIsNotNone(result.stop)
        self.assertFalse(any(self.sim.motor.pwm))
        applied = self.sim.pump(LockResult(result.lock_write.request_id, True))
        self.assertEqual(applied.status.state, "STOP_LOCKED")
        self.assertIn(("lock", "APPLIED"), [(a.command_id, a.result) for a in applied.acks])

    def test_panel_lock_stop_priority_and_persistence(self):
        packet = self.active()
        cid = self.post("LOCK_STOP")["id"]
        result = self.deliver(packet)
        self.assertIsNotNone(result.stop)
        self.assertFalse(any(self.sim.motor.pwm))
        with TemporaryDirectory() as root:
            path = Path(root) / "agv"
            with AGVStore(path, create=True) as store:
                store.boot_report(self.sim.boot, checks_ok=True, zero_confirmed=True)
                locked = self.sim.pump(store.store_lock(result.lock_write))
                self.assertIn((cid, "APPLIED"), [(a.command_id, a.result) for a in locked.acks])
                self.assertEqual(locked.status.state, "STOP_LOCKED")
            with AGVStore(path) as store:
                self.assertTrue(store.boot_report("next", checks_ok=True, zero_confirmed=True).locked)

    def test_retry_with_obstacle(self):
        packet = self.active()
        result = self.deliver(packet, events=(Obstacle(),))
        self.assertIsNotNone(result.stop)
        self.assertFalse(any(self.sim.motor.pwm))
        self.tick(3)
        self.assertEqual(self.sim.runner.status.state, "BLOCKED")

    def test_retry_with_connection_loss(self):
        packet = self.active()
        self.assertTrue(self.sim.edge.receive(packet))
        self.sim.disconnect()
        self.assertFalse(any(self.sim.motor.pwm))
        self.tick(3)
        self.assertEqual(self.sim.runner.status.state, "LINK_LOST")

    def test_malformed_retry_still_reaches_2b(self):
        packet = self.active()
        result = self.deliver(changed(packet, max_pwm=True))
        self.assertFalse(any(self.sim.motor.pwm))
        self.assertIn("OUT_OF_RANGE", [a.reason for a in result.acks])
        self.assertIn("INVALID_EDGE_INPUT", [r.reason for r in result.records])

    def test_retry_never_renews_original_mission_deadline(self):
        start = self.sim.clock()
        packet = self.active()
        deadline = start + self.d.plan.timeout_ms
        # Keep supplying valid cruise frames without reaching a marker.
        while self.sim.clock() < deadline - 25:
            self.sim.scene.index = 0
            self.tick()
            if self.ms % 500 == 0:
                self.assertIsNone(self.deliver(packet).stop)
        self.assertEqual(self.sim.runner.status.state, "AUTO_ACTIVE")
        self.tick()
        self.assertEqual(self.sim.clock(), deadline)
        self.assertFalse(any(self.sim.motor.pwm))
        self.tick()
        self.assertEqual(self.d.outcome.reason, "MISSION_TIMEOUT")
        self.assertEqual(len(self.sim.audit.missions), 1)

    def test_first_batch_conflicting_copies_never_start(self):
        packet = self.issue()
        r = self.deliver(packet, changed(packet, mission_id="other"), packet)
        self.assertEqual([a.reason for a in r.acks], ["ID_CONFLICT"] * 3)
        self.assertEqual(self.d.phase, "ABORTED")
        self.tick(16)
        self.assertFalse(self.sim.audit.missions)
        self.assertFalse(self.sim.audit.nonzero)

    def test_changed_command_id_invalidates_pending_mission(self):
        packet = self.issue()
        result = self.deliver(changed(packet, command_id="different"))
        self.assertEqual(result.acks[0].reason, "START_MISMATCH")
        self.assertEqual(self.d.phase, "ABORTED")
        self.assertEqual(self.deliver(packet).acks[0].result, "REJECTED")
        self.assertFalse(self.sim.audit.missions)

    def test_changed_approval_after_issue(self):
        packet = self.issue()
        self.d.request = replace(self.d.request, request_id="different")
        self.assertEqual(self.deliver(packet).acks[0].reason, "APPROVAL_CHANGED")
        self.assertFalse(self.sim.audit.missions)

    def test_changed_route_after_approval(self):
        packet = self.issue()
        self.d.route["segments"][0]["end"] = "K"
        self.assertEqual(self.deliver(packet).acks[0].reason, "APPROVAL_CHANGED")
        self.assertEqual(self.d.phase, "ABORTED")
        self.assertFalse(self.sim.audit.missions)
        self.assertEqual(self.sim.audit.nonzero, 0)

    def test_history_eviction_and_late_packet_during_new_start(self):
        old = self.active("stop-K")
        self.tick(100)
        self.ready()
        # Fill the command window with real issues rejected by a stale fix.
        for _ in range(HISTORY):
            packet = self.issue()
            self.sim.fix = None
            self.assertEqual(self.deliver(packet).acks[0].result, "REJECTED")
            self.tick(2)
        self.assertEqual(len(self.sim.history.recent), HISTORY)
        self.assertEqual(len(self.sim.audit.starts), HISTORY)
        self.assertNotIn(old.read(SERVER)["command_id"], self.sim.history.recent)
        current = self.issue()
        result = self.deliver(old, current)
        self.assertEqual(result.status.mission_id, current.read(SERVER)["mission_id"])
        self.assertEqual(result.status.state, "AUTO_ACQUIRE")
        self.assertIn("NO_APPROVAL", [a.reason for a in result.acks])
        self.tick(110)
        self.assertEqual(self.d.phase, "ARRIVED")
        self.assertEqual(self.sim.audit.view()["missions"], 2)

    def test_queued_retry_and_actual_stop_same_batch(self):
        packet = self.issue()
        self.post("STOP")
        result = self.deliver(packet, packet)
        self.assertIsNotNone(result.stop)
        self.tick(6)
        self.assertEqual(self.sim.runner.status.state, "STANDBY")
        self.assertFalse(self.sim.audit.missions)
        self.assertFalse(self.sim.audit.nonzero)
