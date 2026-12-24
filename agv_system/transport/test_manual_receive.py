"""AGV sample selection under same-cycle delivery, with the real 2A controller."""
import unittest

from agv_system.control import ChecksPassed, LockResult, ViewFrame
from agv_system.transport import Packet, SERVER
from agv_system.transport.test_transport import LinkFixture


def changed(packet, **fields):
    return Packet.make(packet.name, packet.read(SERVER) | fields)


class ManualReceive(LinkFixture, unittest.TestCase):
    def test_idle_neutral_refresh_does_not_hide_acknowledged_release(self):
        self.mode("MANUAL")
        self.pump(50, ViewFrame("boot", 1, 50))
        self.manual(False, 1)
        self.pump()
        self.pump(100, ViewFrame("boot", 2, 100))
        self.assertEqual(self.manual(False, 2), 2)
        self.pump(150, ViewFrame("boot", 3, 150), down=False)
        self.assertEqual(self.manual(True, 3), 3)
        self.pump()
        self.assertEqual(self.r.status.state, "MANUAL_ACTIVE")
        self.manual(False, 3)
        self.pump(200, ViewFrame("boot", 4, 200), down=False)
        self.assertIsNone(self.manual(True, 4))

    def enter_second_epoch(self):
        self.driving()
        self.previous = next(p for p in self.sent if p.name == "cmd/manual")
        self.assert_sample(self.previous, 2, 2, True)
        self.manual(False, 2)
        self.pump(101)
        self.stopped()
        self.assertEqual((self.r.status.state, self.r.status.drive_epoch),
                         ("MANUAL_READY", 4))
        self.pump(150, ViewFrame("boot", 3, 150))
        self.manual(False, 3)
        self.pump()
        self.pump(200, ViewFrame("boot", 4, 200))
        self.manual(True, 4)
        self.pump()
        self.press, = self.sent
        self.assert_sample(self.press, 4, 2, True)
        self.assertEqual(self.r.permit.expires_ms, 350)

    def assert_sample(self, packet, epoch, seq, pressed):
        data = packet.read(SERVER)
        self.assertEqual((data["drive_epoch"], data["seq"], data["deadman"]),
                         (epoch, seq, pressed))

    def release_packet(self):
        self.manual(False, 4)
        release, = self.server.outgoing()
        self.assert_sample(release, 4, 3, False)
        return release

    def check_stop(self, *, explicit=False, lock=False):
        r = self.pump(201)
        self.assertEqual((r.status.state, r.permit, r.status.drive_epoch),
                         ("STOPPING", None, 5), r.drops)
        self.assertEqual((r.stop.requested_ms, r.stop.deadline_ms), (201, 501))
        self.assertEqual(r.status.pending_mode, None if explicit else "MANUAL")
        self.assertEqual(r.status.inhibits, ("STOP_LOCKED",) if lock else ())
        if lock:
            self.assertTrue(r.lock_write.locked)
        else:
            self.assertIsNone(r.lock_write)

    def check_rearm(self):
        self.stopped()
        s = self.r.status
        self.assertEqual((s.state, s.drive_epoch, s.manual_armed, s.inhibits),
                         ("MANUAL_READY", 6, False, ()))
        self.assertIsNone(self.r.stop)
        self.pump(250, ViewFrame("boot", 5, 250))
        self.assertEqual(self.manual(False, 5), 1)
        self.pump()
        self.assertTrue(self.r.status.manual_armed)
        self.assertIsNone(self.r.permit)
        self.pump(300, ViewFrame("boot", 6, 300))
        self.assertEqual(self.manual(True, 6), 2)
        self.pump()
        self.assertEqual((self.r.status.state, self.r.permit.drive_epoch,
                          self.r.permit.seq, self.r.permit.expires_ms),
                         ("MANUAL_ACTIVE", 6, 2, 450))

    def test_epoch_replay(self):
        for order in ("release", "release-old", "old-release", "old-release-old"):
            with self.subTest(order=order):
                self.setUp()
                self.enter_second_epoch()
                release = self.release_packet()
                for name in order.split("-"):
                    self.edge.receive(release if name == "release" else self.previous)
                self.check_stop()
                self.check_rearm()

    def test_context_and_invalid_samples_in_both_orders(self):
        for field, value in (("boot_id", "old"), ("connection_id", "old"),
                             ("session_id", "old"), ("run_id", "old"),
                             ("drive_epoch", 2), ("tick_id", 999), ("tick_id", 2),
                             ("deadman", 1), ("throttle", 2), ("seq", True)):
            for old_first in (False, True):
                with self.subTest(field=field, value=value, old_first=old_first):
                    self.setUp()
                    self.enter_second_epoch()
                    release = self.release_packet()
                    bad = changed(self.press, **({"seq": 999} | {field: value}))
                    pair = (bad, release) if old_first else (release, bad)
                    for packet in pair:
                        self.edge.receive(packet)
                    self.check_stop()
                    self.check_rearm()

    def test_same_epoch_reorder_and_duplicate(self):
        self.enter_second_epoch()
        release = self.release_packet()
        for packet in (self.press, release, self.press, changed(self.press, seq=1),
                       release, self.press, changed(self.press, seq=4)):
            self.edge.receive(packet)
        self.check_stop()
        self.check_rearm()

    def test_neutral_and_new_press_with_competing_samples(self):
        self.mode("MANUAL")
        self.pump(50, ViewFrame("boot", 1, 50))
        self.manual(False, 1)
        neutral, = self.server.outgoing()
        self.edge.receive(neutral)
        self.edge.receive(changed(neutral, seq=10, deadman=True))
        self.edge.receive(changed(neutral, seq=11, steering=.2))
        self.pump(51)
        self.assertTrue(self.r.status.manual_armed)
        self.assertIsNone(self.r.permit)
        self.pump(100, ViewFrame("boot", 2, 100))
        self.manual(True, 2)
        press, = self.server.outgoing()
        self.edge.receive(press)
        self.edge.receive(changed(neutral, seq=100))
        self.pump(101)
        self.assertEqual((self.r.status.state, self.r.status.drive_epoch,
                          self.r.permit.seq, self.r.permit.expires_ms),
                         ("MANUAL_ACTIVE", 2, 2, 250))
        self.assertFalse(self.r.status.inhibits)
        self.assertIsNone(self.r.lock_write)

    def test_echo_and_release_have_independent_slots(self):
        self.enter_second_epoch()
        self.server.echo(self.gui, self.seen())
        echo, = self.server.outgoing()
        self.edge.receive(echo)
        self.edge.receive(self.release_packet())
        self.edge.receive(changed(echo, session_id="old"))
        self.edge.receive(self.previous)
        self.assertEqual(set(self.edge._samples), {"cmd/manual", "link/echo"})
        self.check_stop()
        self.stopped()
        # Only the delivered 200 ms echo can keep this session beyond 600 ms.
        self.pump(600)
        self.assertTrue(self.r.status.link_ok)
        self.assertIsNone(self.r.permit)
        self.pump(700)
        self.assertIsNone(self.r.status.session_id)

    def test_bounded_replays(self):
        self.enter_second_epoch()
        self.edge.receive(self.release_packet())
        for i in range(1000):
            self.edge.receive(self.previous)
            self.edge.receive(changed(self.press, session_id=str(i), seq=100+i))
            self.assertEqual(len(self.edge._samples), 1)
        self.check_stop()
        self.assertFalse(self.edge._samples)
        self.check_rearm()

    def test_new_press_update_survives_old_packets(self):
        self.enter_second_epoch()
        self.pump(250, ViewFrame("boot", 5, 250))
        self.assertEqual(self.manual(True, 5), 3)
        fresh, = self.server.outgoing()
        for packet in (self.previous, fresh, self.press, fresh,
                       changed(self.press, seq=10, tick_id=4, deadman=False),
                       changed(self.press, seq=100, run_id="old"), self.previous):
            self.edge.receive(packet)
        r = self.pump(251)
        self.assertEqual((r.status.state, r.status.drive_epoch, r.status.inhibits),
                         ("MANUAL_ACTIVE", 4, ()))
        self.assertEqual((r.permit.seq, r.permit.issued_ms, r.permit.expires_ms),
                         (3, 251, 400))
        self.assertIsNone(r.stop)
        self.assertIsNone(r.lock_write)
        self.edge.receive(fresh)
        self.assertEqual(self.pump(260).permit, r.permit)
        self.assertIsNone(self.pump(400).permit)

    def test_release_does_not_refresh_tick_at_expiry(self):
        for t in (349, 350):
            with self.subTest(t=t):
                self.setUp()
                self.enter_second_epoch()
                self.edge.receive(self.release_packet())
                self.edge.receive(self.previous)
                r = self.pump(t)
                self.assertEqual((r.status.state, r.permit, r.status.drive_epoch),
                                 ("STOPPING", None, 5))
                self.assertEqual(r.stop.deadline_ms, t + 300)
                self.assertEqual("STALE_TICK" in r.drops, t == 350)
                self.assertIsNone(r.lock_write)
                self.stopped()
                self.assertEqual(self.r.status.state, "MANUAL_READY")
                self.assertFalse(self.r.status.manual_armed)

    def test_explicit_stop_priority(self):
        for ops in (("STOP",), ("LOCK_STOP",), ("STOP", "LOCK_STOP"), ("LOCK_STOP", "STOP")):
            with self.subTest(ops=ops):
                self.setUp()
                self.gui, self.other = self.other, self.gui  # owner has unlock permission
                self.enter_second_epoch()
                self.edge.receive(self.release_packet())
                ids = {self.server.stop(self.other, lock=op == "LOCK_STOP") for op in ops}
                for packet in self.server.outgoing():
                    self.edge.receive(packet)
                self.edge.receive(self.previous)
                lock = "LOCK_STOP" in ops
                self.check_stop(explicit=True, lock=lock)
                self.assertEqual({(a.command_id, a.result) for a in self.r.acks},
                                 {(cid, "ACCEPTED") for cid in ids})
                self.stopped()
                if lock:
                    self.assertEqual(self.r.status.state, "STOP_LOCKED")
                    self.assertFalse(self.r.acks)
                    self.pump(203, LockResult(self.r.lock_write.request_id, True))
                    self.assertEqual(self.r.status.inhibits, ("STOP_LOCKED",))
                    self.assertFalse(self.server.view(self.gui)["enabled"])
                else:
                    self.assertEqual(self.r.status.state, "STANDBY")
                self.assertEqual(self.r.status.drive_epoch, 5)
                self.assertIsNone(self.r.permit)
                self.assertIsNone(self.r.lock_write)
                self.assertEqual({(a.command_id, a.result) for a in self.r.acks},
                                 {(cid, "APPLIED") for cid in ids})
                if lock:
                    self.pump(204, ChecksPassed())
                    cid = self.command("RESET", confirm_unlock=True)
                    self.assertFalse(self.r.lock_write.locked)
                    self.assertEqual(self.r.status.state, "STOP_LOCKED")
                    self.pump(205, LockResult(self.r.lock_write.request_id, True))
                    self.assertEqual(self.server.acks[cid]["result"], "APPLIED")
                    self.assertEqual(self.r.status.state, "STANDBY")
                    self.assertFalse(self.r.status.inhibits)
                    self.assertIsNone(self.r.permit)
