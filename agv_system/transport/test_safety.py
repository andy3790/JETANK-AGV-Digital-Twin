"""Regression cases for GUI delivery order, pending stops and shutdown."""
import ctypes as c
from dataclasses import replace
import unittest
from unittest.mock import Mock

from agv_system.control import LockResult, Observation, StopReply, VerifiedMockSegment, ViewFrame
from agv_system.transport import EDGE, SERVER, MqttLink, Packet
from agv_system.transport.mqtt import _Message
from agv_system.transport.test_transport import LinkFixture


def callback_link(edge, packets, *, error=0):
    """Drive the real _on_message and close loop without a DLL or socket."""
    link = MqttLink.__new__(MqttLink)
    link.role = EDGE
    link._will = edge.offline()
    link._incoming = []
    link._callbacks = []
    link._inflight = set()
    link._error = None
    link._client = 1
    link._lib = Mock()
    link._lib.disconnect_v5.return_value = 0
    link._on_stop = edge.enqueue_stop

    def read_expiry(props, name, value, skip):
        if props is not None:
            c.cast(value, c.POINTER(c.c_uint32))[0] = props
            return True
        return False

    def loop(*args):
        for packet in packets:
            buf = c.create_string_buffer(packet.payload)
            msg = _Message(1, packet.topic.encode(), c.addressof(buf), len(packet.payload),
                           packet.qos, packet.retain)
            link._on_message(c.pointer(msg), packet.expiry)
        link._on_publish(42, 0, None)
        return error

    link._lib.property_read_int32.side_effect = read_expiry
    link._lib.loop.side_effect = loop
    link.publish = Mock(side_effect=lambda packet: link._inflight.add(42))
    return link


class Safety(LinkFixture, unittest.TestCase):
    def test_short_burst_only_waits_on_first_read_and_yields_under_load(self):
        link = MqttLink.__new__(MqttLink)
        link._incoming, link._inflight = [], {42}
        events = iter(["state", "tick", None])
        delays = []

        def deliver(delay):
            delays.append(delay)
            if link._inflight:
                link._inflight.clear()
            elif (event := next(events)) is not None:
                link._incoming.append(event)

        link._loop = deliver
        self.assertEqual(link.poll(7), ["state", "tick"])
        self.assertEqual(delays, [7, 0, 0, 0])
        link._loop = lambda delay: link._incoming.append(delay)
        self.assertEqual(link.poll(5), [5] + [0] * 7)

    def test_first_press_coincides_with_next_tick(self):
        self.mode("MANUAL")
        self.pump(50, ViewFrame("boot", 1, 50))
        self.manual(False, 1)
        self.pump()
        self.pump(100, ViewFrame("boot", 2, 100))
        self.manual(True, 2)
        self.pump(150, up=False)
        self.assertEqual(self.r.status.state, "MANUAL_ACTIVE")
        names = [p.name for p in self.received]
        self.assertLess(names.index("status/state"), names.index("link/tick"))
        for packet in self.received:
            self.server.receive(packet)
            # A poll between two publishes must not forget the current screen.
            self.assertTrue(self.server.view(self.gui)["current"], packet.name)
        self.assertEqual(self.r.permit.expires_ms, 250)

    def press(self, seen, **kwargs):
        return self.server.manual(self.gui, seen, deadman=True, throttle=.3,
                                  steering=0, view_frame_id=3, **kwargs)

    def test_release_survives_delayed_press(self):
        self.driving()
        self.pump(150, ViewFrame("boot", 3, 150))
        old = self.seen()
        self.pump(200, ViewFrame("boot", 4, 200))
        self.manual(False, 4)
        self.press(old)
        self.pump()
        body = self.sent[0].read(SERVER)
        self.assertEqual((body["tick_id"], body["seq"], body["deadman"],
                          self.r.status.state, self.r.permit),
                         (5, 3, False, "STOPPING", None))

    def test_same_tick_release_then_new_epoch(self):
        self.driving()
        self.pump(150, ViewFrame("boot", 3, 150))
        old = self.seen()
        self.assertEqual(self.press(old), 3)
        self.assertIsNone(self.press(old))
        self.assertEqual(self.manual(False, 3), 4)
        self.assertIsNone(self.press(self.seen()))
        self.pump()
        self.assertFalse(self.sent[0].read(SERVER)["deadman"])
        self.assertIsNone(self.r.permit)
        self.stopped()
        self.assertGreater(self.r.status.drive_epoch, old.drive_epoch)
        self.pump(200, ViewFrame("boot", 4, 200))
        self.assertEqual(self.manual(False, 4), 1)
        self.pump()
        with self.assertRaises(PermissionError):
            self.press(old)
        self.assertIsNone(self.manual(True, 4))
        self.pump(250, ViewFrame("boot", 5, 250))
        self.assertEqual(self.manual(True, 5), 2)
        self.pump()
        self.assertEqual((self.r.status.state, self.r.permit.expires_ms),
                         ("MANUAL_ACTIVE", 400))

    def test_source_order_and_lost_release(self):
        self.driving()
        self.pump(150, ViewFrame("boot", 3, 150))
        self.assertEqual(self.press(self.seen(), input_seq=10), 3)
        self.pump()
        self.pump(200, ViewFrame("boot", 4, 200))
        for seq in (9, 10):
            self.assertIsNone(self.press(self.seen(), input_seq=seq))
        self.assertEqual(self.server.manual(self.gui, self.seen(), deadman=False,
                                          throttle=0, steering=0, view_frame_id=4,
                                          input_seq=12), 4)
        self.assertIsNone(self.press(self.seen(), input_seq=11))
        self.pump(down=False)
        self.assertFalse(self.sent[0].read(SERVER)["deadman"])
        self.pump(250)
        self.assertIsNone(self.press(self.seen(), input_seq=13))
        self.assertEqual(self.r.permit.expires_ms, 300)
        self.pump(300)
        self.assertFalse(self.sent)
        self.assertIsNone(self.r.permit)

    def test_ready_repress_requires_screen_confirmation(self):
        self.mode("MANUAL")
        self.pump(50, ViewFrame("boot", 1, 50))
        self.manual(False, 1)
        self.pump()
        self.pump(100, ViewFrame("boot", 2, 100))
        self.manual(True, 2)
        self.manual(False, 2)
        release, = self.server.outgoing()
        self.pump(150, ViewFrame("boot", 3, 150))
        before = self.seen()
        self.assertIsNone(self.press(before))
        self.edge.receive(release)
        self.pump()
        self.assertIsNone(self.r.permit)
        self.assertIsNone(self.press(before))
        self.assertEqual(self.press(self.seen()), 4)
        self.pump()
        self.assertEqual(self.r.permit.expires_ms, 300)

    def test_lock_loss_then_stop_or_close(self):
        for close in (False, True):
            with self.subTest(close=close):
                self.setUp()
                self.driving()
                lock = self.server.stop(self.other, lock=True)
                self.pump(down=False)
                if close:
                    self.server.close_screen(self.gui)
                else:
                    self.server.stop(self.other)
                self.pump()
                stop = self.sent[0].read(SERVER)["command_id"]
                self.stopped()
                self.assertEqual(self.server.acks[stop]["result"], "APPLIED")
                view = self.server.view(self.other if close else self.gui)
                self.assertEqual((view["stop_pending"], view["enabled"],
                                  view["zero_confirmed"]), (lock, False, False))
                self.assertEqual(view["lock_pending"], lock)
                if not close:
                    with self.assertRaises(PermissionError):
                        self.server.echo(self.gui, self.seen())
                    with self.assertRaises(PermissionError):
                        self.command("SET_MODE", mode="AUTO")

    def test_only_matching_lock_ack_and_state_resolve_lock(self):
        self.driving()
        old = self.server.stop(self.other, lock=True)
        self.pump()
        old_accept = next(p for p in self.received if p.name == "ack")
        lock = self.server.stop(self.other, lock=True)
        self.pump(down=False)
        new_request, = self.sent
        self.stopped()
        self.pump(110, LockResult(self.r.lock_write.request_id, True))
        old_final = next(p for p in self.received if p.name == "ack")
        self.assertEqual(self.server.acks[old]["result"], "APPLIED")
        for p in (old_accept, old_final):
            self.assertFalse(self.server.receive(p))
        self.assertEqual(self.server.view(self.gui)["lock_pending"], lock)
        self.edge.receive(new_request)
        self.pump(120, up=False)
        accepted = next(p for p in self.received if p.name == "ack")
        self.pump(130, StopReply(self.r.stop.stop_id, "stop_returned"),
                  LockResult(self.r.lock_write.request_id, True), up=False)
        ack = next(p for p in self.received if p.name == "ack")
        state = next(p for p in self.received if p.name == "status/state")
        self.assertTrue(self.server.receive(ack))
        self.assertFalse(self.server.receive(accepted))
        self.assertEqual(self.server.view(self.gui)["lock_pending"], lock)
        self.assertTrue(self.server.receive(state))
        view = self.server.view(self.gui)
        self.assertIsNone(view["stop_pending"])
        self.assertFalse(view["enabled"])
        self.assertEqual(view["state"]["state"], "STOP_LOCKED")
        self.assertIsNone(self.r.permit)

    def test_failed_lock_storage_survives_reconnect(self):
        self.login()
        lock = self.server.stop(self.other, lock=True)
        self.pump()
        self.stopped()
        self.pump(10, LockResult(self.r.lock_write.request_id, False))
        self.assertEqual(self.server.acks[lock]["result"], "ABORTED")
        self.server.disconnected()
        self.server.connected()
        self.pump(1050)
        self.assertEqual(self.server.view(self.gui)["lock_pending"], lock)
        self.assertIsNone(self.r.permit)

    def test_lock_during_offline_puback(self):
        self.driving()
        self.server.stop(self.other, lock=True)
        link = callback_link(self.edge, self.server.outgoing())
        link.close(self.edge.offline())
        result = self.edge.disconnected(110)
        self.assertEqual((len(link._incoming), result.status.inhibits, result.permit),
                         (0, ("STOP_LOCKED", "LINK_LOST"), None))
        self.assertTrue(result.lock_write.locked)
        self.assertIsNotNone(result.stop)

    def test_shutdown_error_after_local_disconnect(self):
        self.driving()
        self.manual(False, 2)
        queued = self.server.outgoing()
        cid = self.server.stop(self.other, lock=True)
        lock, = self.server.outgoing()
        offline = self.edge.offline()
        link = callback_link(self.edge, [*queued, replace(lock, retain=True), lock, lock], error=7)
        result = self.edge.disconnected(101)
        self.assertIsNone(result.permit)
        with self.assertRaises(ConnectionError):
            link.close(offline)
        with self.assertRaises(ConnectionError):
            link.poll()
        self.assertFalse(link._incoming)
        result = self.edge.step(102)
        self.assertEqual([(a.command_id, a.result) for a in result.acks],
                         [(cid, "ACCEPTED")] * 2)
        self.assertTrue(result.lock_write.locked)
        self.assertIsNone(result.permit)
        result = self.edge.step(103, StopReply(result.stop.stop_id, "stop_returned"),
                                LockResult(result.lock_write.request_id, True))
        self.assertEqual(result.acks[0].result, "APPLIED")
        self.edge.prepare()
        result = self.edge.connected(104)
        self.assertEqual(result.status.state, "STOP_LOCKED")
        self.assertIsNone(result.status.session_id)
        self.assertIsNone(result.permit)

    def test_gui_timeout_after_confirmed_stop(self):
        self.driving()
        self.server.stop(self.other)
        self.pump(110)
        self.stopped()
        self.assertTrue(self.server.view(self.gui)["zero_confirmed"])
        for t in range(150, 600, 50):
            self.pump(t)
        self.pump(599)
        self.assertTrue(self.server.view(self.gui)["owner"])
        self.assertFalse(self.sent)
        self.pump(600, down=False)
        self.assertEqual([p.name for p in self.sent], ["cmd/stop"])
        body = self.sent[0].read(SERVER)
        self.assertEqual(body["op"], "STOP")
        self.assertEqual(self.server.view(self.gui)["stop_pending"], body["command_id"])
        self.assertFalse(self.server.outgoing())
        self.assertIsNone(self.r.permit)
        self.edge.receive(self.sent[0])
        self.pump(601)
        self.assertEqual(self.server.acks[body["command_id"]]["result"], "ACCEPTED")
        self.assertFalse(self.server.view(self.gui)["zero_confirmed"])
        self.stopped()
        self.assertEqual(self.server.acks[body["command_id"]]["result"], "APPLIED")
        view = self.server.view(self.gui)
        self.assertTrue(view["zero_confirmed"])
        self.assertFalse(view["enabled"])
        self.assertIsNone(view["stop_pending"])

    def test_timeout_does_not_cancel_approved_local_handover(self):
        self.segment = VerifiedMockSegment(
            run_id="run", mission_id="m", environment_id="env", map_version="v1",
            segment_id="seg", checkpoint_id="end", profile_id="slow", max_pwm=.2,
            max_silence_ms=900, mission_timeout_ms=3000, braking_ms=70, is_destination=False)
        self.setUp()
        self.login()
        self.command("OPEN_RUN", run_id="run", environment_id="env", map_version="v1")
        self.command("SET_MODE", mode="AUTO")
        self.stopped()
        self.command("START_AUTO", mission_id="m", task="TO_CHECKPOINT",
                     loss_policy="TO_CHECKPOINT", max_pwm=.2, segment_id="seg",
                     checkpoint_id="end", map_version="v1", profile_id="slow",
                     max_silence_ms=900, mission_timeout_ms=3000)
        for i in range(1, 4):
            self.pump(i*50, Observation("boot", "run", "m", self.r.status.drive_epoch,
                                        i, i*50, True, collision_state="CLEAR",
                                        segment_confirmed=True))
        self.assertEqual(self.r.status.state, "AUTO_ACTIVE")
        # Advance only the RPi clock to the GUI deadline. A live AGV permit is
        # required for 2A's handover on an explicit MQTT disconnect.
        self.now = 500
        self.assertFalse(self.server.outgoing())
        self.assertFalse(self.server.view(self.gui)["owner"])
        result = self.edge.disconnected(160)
        self.assertEqual(result.status.state, "AUTO_LOCAL")
        self.assertEqual(result.status.remaining_local_ms, 670)
        self.assertIsNone(result.permit)
        self.edge.prepare()
        self.edge.connected(170)
        for packet in self.edge.outgoing():
            self.server.receive(packet)
        self.assertFalse(self.server.outgoing())
        self.server.stop(self.other)
        self.edge.receive(self.server.outgoing()[0])
        self.assertIsNotNone(self.edge.step(180).stop)
