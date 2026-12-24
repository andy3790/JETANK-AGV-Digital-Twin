"""Deterministic in-memory broker. AGV and server clocks deliberately differ."""
from dataclasses import replace
import unittest

from agv_system.control import (
    BootReport, ChecksPassed, Controller, LockResult, Observation, StopReply, ViewFrame,
)
from agv_system.transport import AgvAdapter, ControlServer, EDGE, SERVER, Packet, new_id


class LinkFixture:
    segment = None

    def setUp(self):
        self.now = 0
        self.edge = AgvAdapter(Controller("boot", mock_max_pwm=.4, mock_segment=self.segment))
        self.server = ControlServer(lambda: 80000 + self.now)
        self.server.connected()
        self.gui = self.server.open_screen(operate=True, stop=True)
        self.other = self.server.open_screen(operate=True, stop=True, unlock=True)
        self.will = self.edge.prepare()
        self.r = self.edge.connected(0, BootReport(False, True, True))
        self.first = self.edge.outgoing()
        for p in self.first:
            self.assertTrue(self.server.receive(p))

    def seen(self, screen=None):
        return self.server.view(screen or self.gui)["seen"]

    def pump(self, now=None, *events, up=True, down=True):
        if now is not None:
            self.now = now
        self.sent = self.server.outgoing()
        if down:
            for p in self.sent:
                self.edge.receive(p)
        self.r = self.edge.step(self.now, *events)
        self.received = self.edge.outgoing()
        if up:
            for p in self.received:
                self.server.receive(p)
        return self.r

    def claim(self):
        cid = self.server.claim(self.gui, self.seen())
        self.pump()
        self.assertEqual(self.server.acks[cid]["result"], "APPLIED")
        self.assertFalse(self.server.view(self.gui)["enabled"])

    def login(self):
        self.claim()
        self.server.echo(self.gui, self.seen())
        self.pump()
        self.assertTrue(self.server.view(self.gui)["enabled"])

    def command(self, op, **fields):
        cid = self.server.command(self.gui, self.seen(), op, **fields)
        self.pump()
        return cid

    def open_run(self, run="run"):
        self.command("OPEN_RUN", run_id=run, environment_id="env", map_version=None)
        self.assertEqual(self.r.status.run_id, run)

    def stopped(self):
        self.pump(self.now+1, StopReply(self.r.stop.stop_id, "stop_returned"))
        self.assertIsNone(self.r.permit)

    def mode(self, mode):
        self.login()
        self.open_run()
        self.command("SET_MODE", mode=mode)
        self.stopped()
        self.assertEqual(self.r.status.state, mode + "_READY")

    def manual(self, pressed, frame):
        return self.server.manual(self.gui, self.seen(), deadman=pressed,
                                  throttle=.3 if pressed else 0, steering=0,
                                  view_frame_id=frame)

    def driving(self):
        self.mode("MANUAL")
        self.pump(50, ViewFrame("boot", 1, 50))
        self.assertEqual(self.manual(False, 1), 1)
        self.pump()
        self.assertTrue(self.r.status.manual_armed)
        self.pump(100, ViewFrame("boot", 2, 100))
        self.server.echo(self.gui, self.seen())
        self.assertEqual(self.manual(True, 2), 2)
        self.pump()
        self.assertEqual(self.r.permit.expires_ms, 250)


class Link(LinkFixture, unittest.TestCase):
    def test_01_retained_and_route(self):
        self.server.disconnected()
        self.server.connected()
        for p in self.first:
            self.server.receive(p)
        self.assertIsNone(self.seen())  # duplicate tick cannot re-open control
        self.pump(50)
        self.assertIsNone(self.seen())  # old snapshot cannot satisfy reconciliation
        self.pump(1000)
        self.assertIsNotNone(self.seen())
        self.server.claim(self.gui, self.seen())
        packet, = self.server.outgoing()
        for bad in (replace(packet, retain=True), replace(packet, topic="AGV_02/cmd/control"),
                    replace(packet, expiry=None), replace(packet, qos=0)):
            self.assertFalse(self.edge.receive(bad))
        self.pump()
        self.assertIsNone(self.r.status.session_id)
        self.assertIsNone(self.r.permit)

    def test_02_09_duplicate_start_and_late_ack(self):
        self.mode("AUTO")
        self.assertIsNone(self.r.permit)
        cid = self.command("START_AUTO", mission_id="m", max_pwm=.4,
                           task="FOLLOW_LINE", loss_policy="STOP")
        request, = self.sent
        ack = next(p for p in self.received if p.name == "ack")
        self.assertEqual(self.server.acks[cid]["result"], "ACCEPTED")
        self.edge.receive(request)
        self.pump()
        self.assertFalse(self.r.records)
        self.assertEqual(self.r.acks[0].result, "ACCEPTED")
        for i in range(1, 4):
            self.pump(10*i, Observation("boot", "run", "m", self.r.status.drive_epoch,
                                        i, i*10, True))
        self.assertIsNotNone(self.r.permit)
        self.assertFalse(self.server.receive(ack))
        self.assertEqual(self.server.acks[cid]["result"], "APPLIED")
        self.edge.receive(request)
        self.pump(40)
        self.assertEqual(self.r.acks[0].result, "APPLIED")
        self.assertFalse(self.r.records)
        self.edge.receive(Packet.make("cmd/control", dict(request.read(SERVER), max_pwm=.2)))
        self.pump()
        self.assertEqual(self.r.acks[0].reason, "ID_CONFLICT")
        self.assertEqual(self.server.view(self.gui)["state"]["state"], "AUTO_ACTIVE")
        self.assertEqual(self.server.outgoing(), [])

    def test_07_09_manual_expiry_reordering(self):
        self.driving()
        sample = next(p for p in self.sent if p.name == "cmd/manual")
        original = sample.read(SERVER)
        self.pump(150)
        self.server.echo(self.gui, self.seen())
        for n in (2, 1):
            self.edge.receive(Packet.make("cmd/manual", dict(original, seq=n)))
            self.pump()
            self.assertIn("STALE_SAMPLE", self.r.drops)
            self.assertEqual(self.r.permit.expires_ms, 250)
        self.edge.receive(Packet.make("cmd/manual", dict(original, seq=3)))
        self.pump(250)
        self.assertIn("STALE_TICK", self.r.drops)
        self.assertIsNone(self.r.permit)
        self.stopped()
        self.assertFalse(self.r.status.manual_armed)
        with self.assertRaises(PermissionError):
            self.manual(True, 2)

    def test_08_no_server_echo_or_first_echo(self):
        self.claim()
        with self.assertRaises(PermissionError):
            self.command("OPEN_RUN", run_id="r", environment_id="e", map_version=None)
        for t in range(50, 501, 50):
            self.pump(t)
            self.server.view(self.gui)
            self.assertFalse(self.sent)
        self.assertIsNone(self.r.status.session_id)
        self.stopped()
        self.assertEqual(self.r.status.state, "LINK_LOST")

    def test_08_one_way_and_server_exit(self):
        for direction in ("up", "down", "server"):
            with self.subTest(direction=direction):
                self.setUp()
                self.driving()
                if direction == "server":
                    self.server.disconnected()
                for t in range(150, 601, 50):
                    if direction == "down" and t % 100 == 0:
                        self.server.echo(self.gui, self.seen())
                    events = ()
                    if self.r.stop:
                        events = (StopReply(self.r.stop.stop_id, "stop_returned"),)
                    self.pump(t, *events, up=direction != "up", down=direction != "down")
                    if t >= 250:
                        self.assertIsNone(self.r.permit)
                self.assertIsNone(self.r.status.session_id)
                self.assertFalse(self.server.view(self.gui)["enabled"])
                self.stopped()
                self.assertEqual(self.r.status.state, "LINK_LOST")

    def test_08_close_screen_prioritizes_stop(self):
        self.driving()
        self.manual(True, 2)
        self.server.close_screen(self.gui)
        self.pump()
        self.assertEqual([p.name for p in self.sent], ["cmd/stop"])
        self.assertIsNone(self.r.permit)
        with self.assertRaises(PermissionError):
            self.server.view(self.gui)
        self.stopped()
        self.pump(600)
        self.assertIsNone(self.r.status.session_id)

    def test_08_22_broker_restart_and_late_will(self):
        self.driving()
        old = self.sent
        self.manual(True, 2)
        self.server.disconnected()
        self.now = 110
        self.r = self.edge.disconnected(self.now)
        self.assertIsNone(self.r.permit)
        self.stopped()
        self.server.connected()
        self.assertEqual(self.server.outgoing(), [])
        self.assertIsNone(self.seen())
        self.edge.prepare()
        self.edge.connected(120)
        fresh = self.edge.outgoing()
        for name in ("status/availability", "link/tick", "status/state"):
            self.server.receive(next(p for p in fresh if p.name == name))
            self.assertEqual(self.seen() is not None, name == "status/state")
        self.assertFalse(self.server.receive(self.will))
        for p in self.first:
            self.assertFalse(self.server.receive(p))
        for p in old:
            self.edge.receive(p)
        self.pump(130)
        self.assertIn("BAD_SESSION", self.r.drops)
        self.assertEqual(self.r.status.run_id, "run")
        self.assertEqual(self.r.status.state, "LINK_LOST")
        self.assertIsNone(self.r.permit)
        self.login()
        self.pump(140, ChecksPassed())
        self.command("RESET")
        self.assertEqual(self.r.status.state, "STANDBY")
        self.assertIsNone(self.r.permit)

    def test_09_age_table(self):
        for name, age in (("cmd/control", 500), ("link/echo", 250), ("cmd/manual", 150)):
            for offset in (-1, 0):
                with self.subTest(topic=name, offset=offset):
                    self.setUp()
                    seen = self.seen()
                    if name == "cmd/control":
                        self.server.claim(self.gui, seen)
                    elif name == "link/echo":
                        self.claim()
                        self.server.echo(self.gui, self.seen())
                    else:
                        self.mode("MANUAL")
                        self.pump(50, ViewFrame("boot", 1, 50))
                        self.manual(False, 1)
                    p, = self.server.outgoing()
                    self.edge.receive(p)
                    self.pump((50 if name == "cmd/manual" else 0) + age + offset)
                    errors = list(self.r.drops) + [a.reason for a in self.r.acks]
                    if offset < 0:
                        self.assertFalse(self.r.drops)
                        self.assertNotIn("STALE_TICK", errors)
                    else:
                        self.assertIn("STALE_TICK", errors)

    def test_09_claim_ids_and_revision(self):
        self.server.claim(self.gui, self.seen())
        p, = self.server.outgoing()
        body = p.read(SERVER)
        for key, value, reason in (
                ("boot_id", "other", "BAD_SESSION"), ("connection_id", "bad", "BAD_SESSION"),
                ("session_id", "", "BAD_PAYLOAD"), ("expected_rev", True, "BAD_PAYLOAD"),
                ("expected_rev", 0, "REV_MISMATCH"), ("tick_id", 99, "STALE_TICK"),
                ("tick_id", "1", "BAD_PAYLOAD"), ("op", "claim", "BAD_PAYLOAD")):
            self.edge.receive(Packet.make(p.name, {**body, key: value, "command_id": new_id()}))
            self.pump()
            self.assertEqual(self.r.acks[0].reason, reason)
        self.edge.receive(p)
        self.pump(500)
        self.assertEqual(self.r.acks[0].reason, "STALE_TICK")

    def test_10_stop_and_lock_preempt_transition_on_loss(self):
        self.login()
        self.open_run()
        transition = self.command("SET_MODE", mode="AUTO")
        self.server.command(self.gui, self.seen(), "END_RUN")
        self.server.stop(self.other)
        self.server.stop(self.other, lock=True)
        packets = self.server.outgoing()
        self.assertEqual([p.name for p in packets], ["cmd/stop"]*2)
        for p in packets:
            self.edge.receive(p)
        result = self.edge.disconnected(5)
        self.assertIn((transition, "ABORTED"), [(a.command_id, a.result) for a in result.acks])
        self.assertIsNone(result.status.pending_mode)
        self.assertEqual(set(result.status.inhibits), {"STOP_LOCKED", "LINK_LOST"})
        self.assertTrue(result.lock_write.locked)
        self.assertIsNone(result.permit)

    def test_conflict_and_release(self):
        self.server.claim(self.gui, self.seen())
        with self.assertRaises(PermissionError):
            self.server.claim(self.other, self.seen(self.other))
        self.pump()
        old = self.r.status.session_id
        for screen, seen in ((self.other, self.seen(self.other)), (self.gui, self.seen(self.other)),
                             (self.gui, replace(self.seen(), tick_id=999))):
            with self.assertRaises(PermissionError):
                self.server.echo(screen, seen)
        self.command("RELEASE")
        self.stopped()
        self.server.claim(self.other, self.seen(self.other))
        self.pump()
        self.assertNotEqual(old, self.r.status.session_id)

    def test_lock_unlock_roles(self):
        self.login()
        viewer = self.server.open_screen()
        with self.assertRaises(PermissionError):
            self.server.stop(viewer)
        self.server.stop(self.other, lock=True)
        self.pump()
        self.pump(1, LockResult(self.r.lock_write.request_id, True))
        self.stopped()
        self.assertEqual(self.r.status.state, "STOP_LOCKED")
        with self.assertRaises(PermissionError):
            self.command("RESET", confirm_unlock=True)

    def test_11_missing_stop_reply_keeps_gui_unconfirmed(self):
        self.driving()
        cid = self.server.stop(self.other)
        self.pump()
        self.assertEqual(self.server.acks[cid]["result"], "ACCEPTED")
        self.assertFalse(self.server.view(self.gui)["zero_confirmed"])
        with self.assertRaises(PermissionError):
            self.server.echo(self.gui, self.seen())
        self.pump(400, StopReply("wrong", "stop_returned"))
        self.assertEqual(self.server.acks[cid]["reason"], "STOP_UNCONFIRMED")
        self.assertFalse(self.server.view(self.gui)["enabled"])
        self.assertFalse(self.server.view(self.gui)["zero_confirmed"])
        self.assertIsNone(self.r.permit)
        retry = self.server.stop(self.other)
        self.assertNotEqual(retry, cid)
        self.pump()
        self.stopped()
        self.assertTrue(self.server.view(self.gui)["zero_confirmed"])
        self.assertFalse(self.server.view(self.gui)["enabled"])

    def test_09_original_screen_tick_and_wrong_session(self):
        self.login()
        seen = self.seen()
        self.pump(100)
        self.server.command(self.gui, seen, "OPEN_RUN", run_id="r",
                            environment_id="e", map_version=None)
        packet, = self.server.outgoing()
        body = packet.read(SERVER)
        self.assertEqual(body["tick_id"], seen.tick_id)
        self.assertNotEqual(body["tick_id"], self.seen().tick_id)
        self.edge.receive(Packet.make(packet.name, dict(body, session_id="wrong")))
        self.pump()
        self.assertEqual(self.r.acks[0].reason, "BAD_SESSION")
        self.assertIsNone(self.r.status.run_id)
        self.server.echo(self.gui, self.seen())
        self.pump()
        echo, = self.sent
        self.edge.receive(echo)
        self.pump(200)
        self.assertIn("STALE_TICK", self.r.drops)
        self.pump(600)
        self.assertIsNone(self.r.status.session_id)

    def test_stop_bypasses_context_but_not_format(self):
        self.driving()
        body = dict(op="STOP", command_id="new", reason="test", tick_id=0,
                    session_id="old", expected_rev=0)
        packet = Packet.make("cmd/stop", body)
        self.assertFalse(self.edge.receive(replace(packet, retain=True)))
        self.edge.receive(Packet.make("cmd/stop", dict(body, throttle=1)))
        self.pump()
        self.assertEqual(self.r.acks[0].reason, "BAD_PAYLOAD")
        self.assertIsNotNone(self.r.permit)
        self.edge.receive(packet)
        result = self.edge.step(200, telemetry={"value": float("nan")},
                                perception={"boot_id": "old"})
        self.assertEqual(self.edge.drops["BAD_SAMPLE"], 2)
        self.assertIsNotNone(result.stop)
        self.assertIsNone(result.permit)

    def test_latest_samples_and_periods(self):
        for t in range(10, 1001, 10):
            self.edge.step(t, perception=dict(boot_id="boot", frame_id=t))
        packets = self.edge.outgoing()
        self.assertCountEqual([p.name for p in packets],
                              ["link/tick", "status/state", "telemetry", "perception"])
        latest = {p.name: p.read(EDGE) for p in packets}
        self.assertEqual(latest["link/tick"]["tick_id"], 21)
        self.assertEqual(latest["perception"]["frame_id"], 910)
        self.assertIsNone(latest["telemetry"]["measured_speed"])

    def test_21_run_boundary_and_old_event(self):
        self.login()
        self.open_run("A")
        event = next(p for p in self.received if p.name == "event")
        old = next(p for p in self.received if p.name == "status/state")
        self.command("END_RUN")
        self.stopped()
        self.open_run("B")
        self.assertFalse(self.server.receive(event))
        self.assertFalse(self.server.receive(old))
        self.assertEqual(self.seen().run_id, "B")
        self.assertEqual([e["run_id"] for e in self.server.events
                          if e["type"] == "RUN_OPENED"], ["A", "B"])

    def test_history_is_independent(self):
        batch = dict(device_id="AGV_01", run_id="r", batch_id="b", items=[
            dict(item_id=k, seq=i, kind="event", occurred_at="utc", payload={})
            for i, k in enumerate(("a", "b"))])
        source, sink = self.edge.history, self.server.history
        with self.assertRaises(ValueError):
            source.send_batch(dict(batch, padding="가"*12000))
        source.send_batch(batch)
        self.server.receive(source.outgoing()[0])
        self.login()
        self.assertEqual(sink.take(), batch)
        self.assertFalse(sink.outgoing())
        with self.assertRaises(ValueError):
            sink.confirmed("b", "r", ["other"])
        sink.confirmed("b", "r", ["a"])
        receipt, = sink.outgoing()
        self.edge.receive(Packet.make("log/receipt", dict(receipt.read(SERVER), run_id="old")))
        with self.assertRaises(ValueError):
            source.take()
        self.edge.receive(receipt)
        self.assertEqual(source.take()["retry_ids"], ["b"])
        self.assertEqual(self.r.status.state, "STANDBY")
