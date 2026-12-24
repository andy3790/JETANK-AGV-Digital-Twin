import unittest
from unittest.mock import Mock

from agv_system.transport import Packet, SERVER

from .session import Console


class CorrelatedStop(unittest.TestCase):
    def test_video_gap_disarms_idle_pad_but_stops_a_live_press(self):
        c = self.console
        screen = c.screens[self.screen]
        state = dict(state="MANUAL_READY", mode="MANUAL")
        c._view = Mock(return_value=dict(state=state, owner=True, zero_confirmed=True,
                                         stop_pending=False))
        c._current = Mock(return_value=True)
        c._fresh_video = Mock(return_value=None)
        c._stop = Mock()
        screen.displayed_token, screen.neutral_sent = "previous", (1, 1)
        c.outgoing()
        self.assertIsNone(screen.displayed_token)
        self.assertIsNone(screen.neutral_sent)
        c._stop.assert_not_called()
        screen.manual_live = True
        c.outgoing()
        c._stop.assert_called_once_with(screen, reason="VIDEO_STALE")
        c._stop.reset_mock()
        screen.manual_live = False
        state["state"] = "MANUAL_ACTIVE"
        c.outgoing()
        c._stop.assert_called_once_with(screen, reason="VIDEO_STALE")

    def test_release_racing_display_uses_only_current_confirmed_frame(self):
        screen = self.console.screens[self.screen]
        seen = Mock(tick_id=9)
        self.console.control.manual = Mock(return_value=3)
        self.console._fresh_video = Mock(return_value=12)
        request = dict(seq=7, down=False, frame="old", releasing_frame="new")
        for accepted in ("old", "new"):
            screen.displayed_token = accepted
            screen.manual_live = True
            self.console._manual(screen, seen, request, releasing=True)
            self.console.control.manual.assert_called_with(
                screen.handle, seen, deadman=False, throttle=0, steering=0,
                view_frame_id=12, input_seq=7)
            self.assertFalse(screen.manual_live)
        # No alternative frame on a press, a neutral acknowledgement or expiry.
        screen.manual_live = True
        with self.assertRaises(PermissionError):
            self.console._manual(screen, seen, request)
        with self.assertRaises(PermissionError):
            self.console._manual(screen, seen, dict(request, down=True, direction="forward"),
                                 releasing=True)
        with self.assertRaises(PermissionError):
            self.console._manual(screen, seen, dict(request, releasing_frame="unknown"), releasing=True)
        self.console._fresh_video.return_value = None
        with self.assertRaises(PermissionError):
            self.console._manual(screen, seen, request, releasing=True)
        self.assertEqual(self.console.control.manual.call_count, 2)

    def setUp(self):
        self.console = Console(clock=lambda: 10)
        self.screen = self.console.open_screen()
        self.console.link(True)
        self.connection = "original"
        self.tick(1, 1, 1)
        self.state(1, 1, 1)

    def tick(self, tick, rev, epoch):
        self.console.receive(Packet.make("link/tick", dict(
            boot_id="b", connection_id=self.connection, tick_id=tick,
            state_rev=rev, drive_epoch=epoch)))

    def state(self, seq, rev, epoch, *, state="STANDBY", output="ZERO_CONFIRMED", inhibits=()):
        self.console.receive(Packet.make("status/state", dict(
            boot_id="b", connection_id=self.connection, state_rev=rev, drive_epoch=epoch,
            session_id=None, run_id=None, link_ok=False, manual_armed=False,
            motor_output=output, state=state, inhibits=inhibits, snapshot_seq=seq)))

    def ack(self, cid, rev, epoch, result="APPLIED"):
        self.console.receive(Packet.make("ack", dict(
            boot_id="b", connection_id=self.connection, state_rev=rev, drive_epoch=epoch,
            command_id=cid, reason="OK", result=result, state="STANDBY")))

    def stop(self, op):
        cid = self.console.action(self.screen, {"op": op})["id"]
        self.assertTrue(any(p.read(SERVER)["command_id"] == cid for p in self.console.outgoing()))
        return cid

    def unconfirmed(self):
        snap = self.console.snapshot(self.screen)
        self.assertFalse(snap["zero_confirmed"])
        self.assertFalse(snap["enabled"])
        self.assertIsNone(snap["seen"])
        self.assertEqual(snap["stop_confirmed"], [])

    def test_stop_reason_is_display_only_and_scoped_to_the_same_epoch(self):
        self.console.receive(Packet.make("event", dict(
            boot_id="b", event_id="b:1", drive_epoch=2, type="STOPPING", reason="TRACK_LOST")))
        self.assertIsNone(self.console.snapshot(self.screen)["stop_reason"])
        self.state(2, 2, 2, state="BLOCKED")
        self.assertEqual(self.console.snapshot(self.screen)["stop_reason"], "TRACK_LOST")
        self.state(3, 3, 3)
        self.assertIsNone(self.console.snapshot(self.screen)["stop_reason"])

    def test_stop_requires_latest_matching_ack_and_new_zero_state(self):
        old = self.stop("STOP")
        new = self.stop("STOP")
        self.ack(old, 2, 2)
        self.state(2, 2, 2)
        self.unconfirmed()
        self.ack(new, 3, 3)
        self.unconfirmed()
        self.state(3, 3, 3, state="STOPPING", output="UNKNOWN")
        self.unconfirmed()
        self.state(4, 4, 3)
        snap = self.console.snapshot(self.screen)
        self.assertTrue(snap["zero_confirmed"])
        self.assertEqual(snap["stop_confirmed"], [new])

    def test_lock_requires_durable_ack_and_cannot_be_cleared_by_reconnect_or_stop(self):
        lock = self.stop("LOCK_STOP")
        self.ack(lock, 2, 2)
        self.state(2, 2, 2)
        self.unconfirmed()
        self.console.link(False)
        self.console.link(True)
        # The AGV can retain its connection token across an RPi transport loss.
        self.tick(2, 2, 2)
        self.state(3, 2, 2, state="STOP_LOCKED", inhibits=["STOP_LOCKED"])
        self.unconfirmed()
        normal = self.stop("STOP")
        self.state(4, 3, 3, state="STOP_LOCKED", inhibits=["STOP_LOCKED"])
        self.ack(normal, 3, 3)
        self.unconfirmed()
        retry = self.stop("LOCK_STOP")
        self.state(5, 4, 4, state="STOP_LOCKED", inhibits=["STOP_LOCKED"])
        self.ack(retry, 4, 4, "ACCEPTED")
        self.unconfirmed()
        self.ack(retry, 4, 4)
        snap = self.console.snapshot(self.screen)
        self.assertTrue(snap["zero_confirmed"])
        self.assertIn(retry, snap["stop_confirmed"])
        self.assertNotIn(lock, snap["stop_confirmed"])
