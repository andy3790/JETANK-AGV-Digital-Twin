"""Deterministic v1.1 FSM scenarios. No device, network, database or real-time sleep."""

import unittest
from dataclasses import replace

from agv_system.control import (
    BootReport, ChecksPassed, Connected, Controller, Disconnected, Fault, LockResult,
    Message, Observation, Obstacle, State as S, StopReply, VerifiedMockSegment, ViewFrame,
)


SEGMENT = VerifiedMockSegment(
    run_id="R1", mission_id="M1", environment_id="E1", map_version="v1",
    segment_id="A-B", checkpoint_id="B", profile_id="slow", max_pwm=.25,
    max_silence_ms=900, mission_timeout_ms=3000, braking_ms=70, is_destination=False,
)


def stop(cid="stop", lock=False):
    return Message("cmd/stop", dict(command_id=cid, reason="operator",
                                    op="LOCK_STOP" if lock else "STOP"))


class Rig:
    """The test owns AGV time, GUI inputs and all mock responses."""

    def __init__(self, segment=None, *, boot="B1", locked=False, start=True, view=False):
        self.fsm = Controller(boot, mock_max_pwm=.4, require_view=view, mock_segment=segment)
        self.t = self.cid = self.frame = self.tick = 0
        self.sid = "S1"
        self.history = []
        self.step()
        self.step(BootReport(locked, True, True), Connected("C1"))
        if start:
            self.claim()
            self.cmd("OPEN_RUN", run_id="R1", environment_id="E1", map_version="v1")

    def step(self, *events, dt=0):
        self.t += dt
        r = self.fsm.step(self.t, *events)
        self.history.append(r)
        if r.tick:
            self.tick = r.tick.tick_id
        self.s = r.status
        self.r = r
        return r

    def link(self):
        return dict(boot_id=self.s.boot_id, connection_id=self.s.connection_id,
                    session_id=self.sid, tick_id=self.tick)

    def command(self, op, **params):
        self.cid += 1
        d = dict(op=op, command_id=f"K{self.cid}", expected_rev=self.s.state_rev, **self.link())
        if op in ("SET_MODE", "END_RUN", "START_AUTO"):
            d.update(run_id="R1")
        if op == "START_AUTO":
            d.update(mission_id="M1", task="FOLLOW_LINE", loss_policy="STOP", max_pwm=.4)
        d.update(params)
        return Message("cmd/control", d)

    def cmd(self, op, **params):
        return self.step(self.command(op, **params)).acks[-1]

    def echo(self, dt=0):
        self.step(dt=dt)
        return self.step(Message("link/echo", self.link()))

    def claim(self, sid="S1"):
        self.sid = sid
        self.cmd("CLAIM")
        self.echo()

    def reply(self, dt=0):
        return self.step(StopReply(self.r.stop.stop_id, "stop_returned"), dt=dt)

    def ready(self, mode="AUTO"):
        self.cmd("SET_MODE", mode=mode)
        return self.reply()

    def observation(self, path=True, **changes):
        self.frame += 1
        e = Observation(self.s.boot_id, self.s.run_id, self.s.mission_id,
                        self.s.drive_epoch, self.frame, self.t + 20, path)
        if self.s.loss_policy == "TO_CHECKPOINT":
            e = replace(e, collision_state="CLEAR", segment_confirmed=True)
        return replace(e, **changes)

    def observe(self, path=True, **changes):
        return self.step(self.observation(path, **changes), dt=20)

    def auto(self, local=False):
        self.ready()
        self.cmd("START_AUTO", **(checkpoint() if local else {}))
        for _ in range(3):
            self.observe()
        return self.r

    def sample(self, seq, down=True, **changes):
        d = dict(**self.link(), run_id="R1", drive_epoch=self.s.drive_epoch, seq=seq,
                 deadman=down, throttle=.3 if down else 0., steering=0., view_frame_id=1)
        d.update(changes)
        return Message("cmd/manual", d)

    def send(self, seq, down=True, **changes):
        self.step(dt=50)
        return self.step(self.sample(seq, down, **changes))

    def manual(self):
        self.ready("MANUAL")
        self.send(1, False)
        return self.send(2)


def checkpoint():
    return dict(task="TO_CHECKPOINT", loss_policy="TO_CHECKPOINT", segment_id="A-B",
                checkpoint_id="B", profile_id="slow", max_pwm=.2, map_version="v1",
                max_silence_ms=900, mission_timeout_ms=3000)


class Scenarios(unittest.TestCase):
    def test_01_restart_and_retained(self):
        f = Controller("new", mock_max_pwm=.4)
        r = f.step(0, BootReport(False, True, True, "old-run"), Connected("C"),
                   Message("cmd/control", {"op": "START_AUTO"}, retained=True))
        self.assertEqual(r.status.state, S.STANDBY)
        self.assertIsNone(r.permit)
        self.assertIsNone(r.status.run_id)
        self.assertEqual(r.records[0].type, "INTERRUPTED")
        self.assertEqual(r.records[0].run_id, "old-run")
        self.assertIn("RETAINED", r.drops)
        self.assertEqual(r.status.authority, "NONE")
        with self.assertRaises(ValueError):
            f.step(-1)

    def test_02_selection_requires_own_stop_even_from_standby(self):
        g = Rig()
        rev, epoch = g.s.state_rev, g.s.drive_epoch
        self.assertEqual(g.cmd("SET_MODE", mode="AUTO").result, "ACCEPTED")
        self.assertEqual((g.s.state, g.s.pending_mode, g.s.mode), (S.STOPPING, "AUTO", "NONE"))
        self.assertEqual(g.cmd("SET_MODE", mode="MANUAL").reason, "BUSY")
        sid = g.r.stop.stop_id
        g.step(StopReply(sid, "already_stopped"))
        self.assertEqual(g.s.state, S.STOPPING)
        r = g.step(StopReply(sid, "already_stopped", verified=True))
        self.assertEqual(r.acks[0].result, "APPLIED")
        self.assertEqual((g.s.state_rev, g.s.drive_epoch), (rev + 2, epoch + 2))
        for _ in range(6):
            self.assertIsNone(g.echo(100).permit)
        self.assertEqual(g.s.state, S.AUTO_READY)
        self.assertIsNone(g.s.mission_id)

    def test_03_three_consecutive_new_frames(self):
        g = Rig()
        g.ready()
        self.assertEqual(g.cmd("START_AUTO").result, "ACCEPTED")
        self.assertIsNone(g.observe(capture_ms=0).permit)
        first = g.observation()
        g.step(first, dt=20)
        g.step(first)
        g.observe()
        self.assertEqual(g.s.state, S.AUTO_ACQUIRE)
        for path in (False, True, True):
            self.assertIsNone(g.observe(path).permit)
        r = g.observe()
        self.assertEqual(g.s.state, S.AUTO_ACTIVE)
        self.assertEqual(r.permit.frame_id, g.frame)
        self.assertEqual(r.acks[0].result, "APPLIED")
        self.assertIn("RUNNING", [e.type for e in r.records])
        self.assertEqual(g.cmd("SET_MODE", mode="AUTO").result, "APPLIED")
        self.assertEqual(g.s.state, S.AUTO_ACTIVE)

    def test_03_timeout(self):
        g = Rig()
        g.ready()
        g.cmd("START_AUTO")
        for _ in range(9):
            g.echo(200)
        r = g.step(g.observation(), dt=200)
        self.assertEqual((r.acks[0].result, r.acks[0].reason), ("ABORTED", "TRACK_NOT_ACQUIRED"))
        self.assertEqual(g.reply().status.state, S.BLOCKED)
        self.assertEqual(g.cmd("RESET").reason, "CHECK_REQUIRED")
        g.step(ChecksPassed())
        self.assertEqual(g.cmd("RESET").state, S.STANDBY)

    def test_04_old_inference_after_auto_to_manual(self):
        g = Rig()
        grant = g.auto().permit
        late = g.observation()
        g.cmd("SET_MODE", mode="MANUAL")
        self.assertIn("CANCELLED", [e.type for e in g.r.records])
        self.assertIsNone(g.step(late, dt=20).permit)
        g.reply()
        self.assertEqual(g.s.drive_epoch, grant.drive_epoch + 2)
        self.assertEqual(g.step(late).drops, ("STALE_CONTEXT",))
        self.assertIsNone(g.r.permit)
        self.assertIsNone(g.s.mission_id)

    def test_05_held_button_and_old_neutral(self):
        g = Rig()
        g.ready("MANUAL")
        self.assertIsNone(g.step(g.sample(1, False)).permit)
        self.assertFalse(g.s.manual_armed)
        self.assertIsNone(g.send(2).permit)
        self.assertIsNone(g.send(3, False, steering=.01).permit)
        self.assertFalse(g.s.manual_armed)
        self.assertTrue(g.send(4, False).status.manual_armed)
        self.assertIsNone(g.step(g.sample(3)).permit)
        self.assertIsNone(g.step(g.sample(5)).permit)
        self.assertEqual(g.send(6, steering=.5).permit.steering, .5)
        self.assertIsNone(g.send(7, False).permit)
        g.reply()
        self.assertFalse(g.s.manual_armed)
        self.assertIsNone(g.send(8).permit)

    def test_06_manual_to_auto(self):
        g = Rig()
        g.manual()
        old = g.sample(3)
        g.ready("AUTO")
        self.assertIsNone(g.step(old).permit)
        self.assertEqual(g.s.state, S.AUTO_READY)
        self.assertEqual(g.r.drops, ("STALE_CONTEXT",))

    def test_07_original_manual_deadline(self):
        g = Rig()
        g.ready("MANUAL")
        g.send(1, False)
        g.step(dt=50)
        msg = g.sample(2)
        grant = g.step(msg, dt=95).permit
        self.assertEqual(grant.expires_ms, 250)
        self.assertEqual(g.echo(54).permit, grant)
        self.assertIsNone(g.step(msg, dt=1).permit)
        self.assertEqual(g.s.state, S.STOPPING)
        self.assertEqual(g.reply().status.state, S.MANUAL_READY)
        self.assertIsNone(g.send(3).permit)

    def test_08_remote_loss(self):
        for scenario in ("gui", "server", "wifi", "broker"):
            with self.subTest(scenario=scenario):
                g = Rig()
                g.auto()
                if scenario in ("gui", "server"):
                    for _ in range(21):
                        g.observe()
                    self.assertEqual(g.t, 480)
                    g.step(dt=20)
                elif scenario == "wifi":
                    g.step(Disconnected("C1"))
                else:
                    g.step(Connected("C2"))
                self.assertIsNone(g.r.permit)
                self.assertIsNone(g.s.session_id)
                self.assertEqual(g.reply().status.state, S.LINK_LOST)
                g.step(Connected("C3"))
                self.assertEqual(g.s.run_id, "R1")
                self.assertEqual(g.cmd("CLAIM").reason, "BAD_SESSION")
                g.claim("S2")
                self.assertEqual(g.cmd("SET_MODE", mode="AUTO").result, "REJECTED")
                g.step(ChecksPassed())
                self.assertEqual(g.cmd("RESET").state, S.STANDBY)
                self.assertIsNone(g.r.permit)

    def test_09_duplicate_conflict_revision_and_stale_tick(self):
        g = Rig()
        g.ready()
        msg = g.command("START_AUTO")
        accepted = g.step(msg).acks[0]
        self.assertEqual(g.step(msg).acks[0], accepted)
        self.assertFalse(g.r.records)
        self.assertEqual(g.step(replace(msg, payload=dict(msg.payload, max_pwm=.1))).acks[0].reason,
                         "ID_CONFLICT")
        for _ in range(3):
            g.observe()
        final = g.r.acks[0]
        self.assertEqual(g.step(msg).acks[0], final)
        self.assertEqual(g.cmd("END_RUN", expected_rev=1).reason, "REV_MISMATCH")
        self.assertEqual(g.cmd("END_RUN", session_id="other").reason, "BAD_SESSION")
        self.assertEqual(g.cmd("END_RUN", boot_id="old").reason, "BAD_SESSION")
        self.assertEqual(g.cmd("END_RUN", connection_id="old").reason, "BAD_SESSION")
        g.step(stop())
        g.reply()
        g.echo(220)
        g.echo(220)
        self.assertEqual(g.cmd("SET_MODE", mode="AUTO", tick_id=1).reason, "STALE_TICK")
        g.ready()
        self.assertEqual(g.cmd("START_AUTO").reason, "ID_CONFLICT")

    def test_09_echo_and_manual_do_not_renew(self):
        g = Rig()
        grant = g.manual().permit
        self.assertEqual(g.step(g.sample(2), dt=40).permit, grant)
        self.assertEqual(g.step(g.sample(1)).drops, ("STALE_SAMPLE",))
        g.echo()
        self.assertIn("STALE_TICK", g.echo().drops)
        self.assertIsNone(g.step(dt=110).permit)
        self.assertEqual(g.s.state, S.STOPPING)

    def test_10_simultaneous_inhibits(self):
        g = Rig()
        g.auto()
        g.cmd("SET_MODE", mode="MANUAL")
        sid = g.r.stop.stop_id
        r = g.step(Disconnected("C1"), stop(), stop("lock", True), Obstacle(), Fault("motor"))
        self.assertIsNone(r.status.pending_mode)
        self.assertEqual(r.stop.stop_id, sid)
        self.assertIn("ABORTED", [a.result for a in r.acks])
        self.assertIsNone(r.permit)
        g.step(LockResult(r.lock_write.request_id, True))
        g.reply()
        self.assertEqual(g.s.state, S.FAULT)
        self.assertEqual(g.s.inhibits, ("FAULT", "STOP_LOCKED", "LINK_LOST", "BLOCKED"))
        g.step(stop("again"))
        self.assertEqual(g.reply().status.state, S.FAULT)

    def test_11_wrong_missing_and_late_stop_reply(self):
        g = Rig()
        g.cmd("SET_MODE", mode="AUTO")
        old = g.r.stop.stop_id
        g.reply()
        g.cmd("SET_MODE", mode="MANUAL")
        current = g.r.stop.stop_id
        g.step(StopReply(old, "stop_returned"), dt=299)
        self.assertEqual(g.s.state, S.STOPPING)
        r = g.step(StopReply(current, "stop_returned"), dt=1)
        self.assertEqual(r.acks[0].reason, "STOP_UNCONFIRMED")
        self.assertEqual(g.s.state, S.FAULT)
        self.assertEqual(g.s.motor_output, "UNKNOWN")
        self.assertEqual(g.cmd("RESET").reason, "STOP_UNCONFIRMED")
        g.step(stop())
        g.reply()
        g.step(ChecksPassed())
        self.assertEqual(g.cmd("RESET").state, S.STANDBY)

    def test_13_capability_and_limits(self):
        g = Rig()
        g.ready()
        self.assertEqual(g.s.collision_state, "NOT_AVAILABLE")
        self.assertEqual(g.cmd("START_AUTO", task="MOVE_TO_AREA").reason, "UNSUPPORTED_CAPABILITY")
        self.assertEqual(g.cmd("START_AUTO", **checkpoint()).reason, "UNSUPPORTED_CAPABILITY")
        for p in (0, -.1, .401, float("nan"), float("inf"), True):
            self.assertEqual(g.cmd("START_AUTO", max_pwm=p).result, "REJECTED")
        self.assertIsNone(g.r.permit)
        self.assertEqual(Controller("B").step(0).status.capabilities, ())

    def test_15_lock_survives_both_restarts_and_unlock_waits_for_storage(self):
        g = Rig()
        g.manual()
        r = g.step(stop(lock=True))
        self.assertTrue(r.lock_write.locked)
        self.assertFalse(g.reply().acks)
        self.assertEqual(g.step(LockResult(r.lock_write.request_id, True)).acks[0].result, "APPLIED")
        g.step(Connected("C2"))
        self.assertEqual(g.reply().status.state, S.STOP_LOCKED)
        h = Rig(boot="B2", locked=r.lock_write.locked, start=False)
        h.claim("S2")
        self.assertEqual(h.s.state, S.STOP_LOCKED)
        h.step(ChecksPassed())
        self.assertEqual(h.cmd("RESET").reason, "UNLOCK_REQUIRED")
        self.assertEqual(h.cmd("RESET", confirm_unlock=True).result, "ACCEPTED")
        req = h.r.lock_write
        self.assertFalse(req.locked)
        h.step(LockResult(r.lock_write.request_id, True))
        self.assertEqual(h.s.state, S.STOP_LOCKED)
        h.step(LockResult(req.request_id, True))
        self.assertEqual(h.s.state, S.STANDBY)
        self.assertIsNone(h.r.permit)
        self.assertIsNone(h.s.run_id)

    def test_16_local_epoch_reconnect_fixed_deadline_and_arrival(self):
        g = Rig(SEGMENT)
        old = g.auto(True).permit
        late = g.observation()
        g.step(Disconnected("C1"), dt=5)
        self.assertEqual(g.s.state, S.AUTO_LOCAL)
        self.assertIsNone(g.r.permit)
        self.assertEqual(g.s.drive_epoch, old.drive_epoch + 1)
        self.assertIsNone(g.step(late, dt=15).permit)
        self.assertEqual(g.s.remaining_local_ms, 900 - 70 - g.t)
        p = g.observe(collision_state="CLEAR", segment_confirmed=True).permit
        self.assertEqual(p.state, S.AUTO_LOCAL)
        self.assertEqual(p.max_pwm, .2)
        g.step(Connected("C2"))
        self.assertEqual(g.s.link_state, "RECONCILING")
        self.assertEqual(g.cmd("CLAIM", session_id="S2").result, "REJECTED")
        g.echo()
        self.assertEqual(g.s.remaining_local_ms, 830 - g.t)
        self.assertIsNone(g.s.session_id)
        r = g.observe(arrived_checkpoint_id="B")
        self.assertIsNone(r.permit)
        self.assertNotIn("ABORTED", [e.type for e in r.records])
        r = g.reply()
        self.assertEqual(g.s.state, S.LINK_LOST)
        self.assertIn(("ABORTED", "CHECKPOINT_REACHED", "M1"),
                      [(e.type, e.reason, e.mission_id) for e in r.records])
        self.assertIsNone(g.s.mission_id)
        self.assertEqual(g.s.run_id, "R1")

    def test_17_local_hazards(self):
        for hazard in (dict(segment_confirmed=False), dict(path=False),
                       dict(sensor_ok=False), dict(collision_state="UNKNOWN"),
                       dict(collision_state="BLOCKED"), dict(arrived_checkpoint_id="other")):
            with self.subTest(hazard=hazard):
                g = Rig(SEGMENT)
                g.auto(True)
                g.step(Disconnected("C1"))
                self.assertIsNone(g.observe(**hazard).permit)
                self.assertEqual(g.s.state, S.STOPPING)
                g.reply()
                self.assertIn("LINK_LOST", g.s.inhibits)
                self.assertIn("FAULT" if "sensor_ok" in hazard else "BLOCKED", g.s.inhibits)
                self.assertIsNone(g.observe().permit)

    def test_17_local_expiry_includes_detection_and_braking(self):
        g = Rig(SEGMENT)
        g.auto(True)
        g.step(Disconnected("C1"), dt=30)
        g.step(Connected("C2"))
        for _ in range(36):
            g.observe()
        self.assertEqual(g.t, 810)
        self.assertEqual(g.r.permit.expires_ms, 830)
        self.assertIsNone(g.observe().permit)
        self.assertEqual(g.reply().status.state, S.LINK_LOST)
        self.assertIsNone(g.observe().permit)

    def test_18_stop_outranks_local_entry_in_either_order(self):
        for events in ((stop(), Disconnected("C1")), (Disconnected("C1"), stop())):
            g = Rig(SEGMENT)
            g.auto(True)
            r = g.step(*events)
            self.assertNotIn("AUTO_LOCAL", [x.type for x in r.records])
            self.assertIsNone(r.permit)
            self.assertIn("LINK_LOST", g.reply().status.inhibits)
            self.assertIsNone(g.s.mission_id)

    def test_every_state_output_matrix(self):
        g = Rig(SEGMENT)
        g.auto(True)
        g.step(Disconnected("C1"))
        g.observe()
        g.observe(path=False)
        g.reply()
        h = Rig()
        h.manual()
        h.step(Obstacle())
        h.reply()
        h.step(stop(lock=True))
        h.step(LockResult(h.r.lock_write.request_id, True))
        h.reply()
        h.step(Fault("driver"))
        h.reply()
        seen, permitted = set(), set()
        for r in g.history + h.history:
            seen.add(r.status.state)
            if r.permit:
                permitted.add(r.status.state)
                self.assertEqual(r.permit.drive_epoch, r.status.drive_epoch)
                self.assertEqual(r.permit.state, r.status.state)
                self.assertFalse(r.status.inhibits)
                self.assertIsNone(r.stop)
        self.assertEqual(seen, set(S))
        self.assertEqual(len(seen), 13)
        self.assertEqual(permitted, {S.MANUAL_ACTIVE, S.AUTO_ACTIVE, S.AUTO_LOCAL})


class ObstaclePriority(unittest.TestCase):
    def assertObstacleStop(self, r):
        self.assertEqual(r.status.state, S.STOPPING)
        self.assertEqual(r.status.inhibits, ("BLOCKED",))
        self.assertIn(("INHIBIT", "OBSTACLE"), [(e.type, e.reason) for e in r.records])
        self.assertIsNotNone(r.stop)
        self.assertIsNone(r.permit)
        self.assertEqual(r.status.motor_output, "UNKNOWN")

    def assertBlocked(self, r):
        self.assertEqual(r.status.state, S.BLOCKED)
        self.assertEqual(r.status.inhibits, ("BLOCKED",))
        self.assertIsNone(r.stop)
        self.assertIsNone(r.permit)
        self.assertEqual(r.status.motor_output, "ZERO_CONFIRMED")

    def assertNeedsNewCheck(self, g):
        ack = g.cmd("RESET")
        self.assertEqual((ack.result, ack.reason), ("REJECTED", "CHECK_REQUIRED"))
        self.assertBlocked(g.r)
        self.assertBlocked(g.step(ChecksPassed(), dt=1))
        ack = g.cmd("RESET")
        self.assertEqual((ack.result, ack.state), ("APPLIED", S.STANDBY))
        self.assertFalse(g.s.inhibits)
        self.assertIsNone(g.s.mission_id)
        self.assertIsNone(g.r.permit)
        self.assertEqual(g.s.motor_output, "ZERO_CONFIRMED")

    def test_obstacle_preempts_auto_start_in_either_order(self):
        for reverse in (False, True):
            with self.subTest(reverse=reverse):
                g = Rig()
                g.ready()
                start = g.command("START_AUTO")
                events = (start, Obstacle()) if reverse else (Obstacle(), start)
                r = g.step(*events)
                self.assertObstacleStop(r)
                self.assertIsNone(r.status.mission_id)
                self.assertEqual([(a.command_id, a.result, a.reason) for a in r.acks],
                                 [(start.payload["command_id"], "REJECTED", "REV_MISMATCH")])
                self.assertFalse(any(e.type == "ACQUIRING" for e in r.records))
                for _ in range(3):
                    pending = g.observe(mission_id="M1")
                    self.assertEqual(pending.stop, r.stop)
                    self.assertIsNone(pending.permit)
                self.assertBlocked(g.reply())
                for _ in range(3):
                    self.assertBlocked(g.observe(mission_id="M1"))
                self.assertNeedsNewCheck(g)

    def test_recurrence_invalidates_checks_before_or_with_reset(self):
        for order in ("later_reset", "obstacle_first", "reset_first"):
            with self.subTest(order=order):
                g = Rig()
                self.assertGreater(g.auto().permit.max_pwm, 0)
                self.assertObstacleStop(g.step(Obstacle()))
                self.assertBlocked(g.reply())
                self.assertBlocked(g.step(ChecksPassed()))
                if order == "later_reset":
                    r = g.step(Obstacle(), dt=1)
                    self.assertBlocked(r)
                    reset = g.command("RESET")
                    g.step(reset, dt=1)
                else:
                    reset = g.command("RESET")
                    events = (reset, Obstacle()) if order == "reset_first" else (Obstacle(), reset)
                    r = g.step(*events, dt=1)
                self.assertEqual([(a.command_id, a.result, a.reason) for a in g.r.acks],
                                 [(reset.payload["command_id"], "REJECTED", "CHECK_REQUIRED")])
                self.assertIn(("INHIBIT", "OBSTACLE"), [(e.type, e.reason) for e in r.records])
                self.assertBlocked(g.r)
                self.assertNeedsNewCheck(g)

    def test_obstacle_invalidates_a_simultaneous_recheck_in_either_order(self):
        for events in ((Obstacle(), ChecksPassed()), (ChecksPassed(), Obstacle())):
            with self.subTest(events=events):
                g = Rig()
                g.auto()
                g.step(Obstacle())
                g.reply()
                self.assertBlocked(g.step(*events))
                self.assertNeedsNewCheck(g)

    def test_obstacle_preempts_local_entry_and_keeps_both_inhibits(self):
        loss = Disconnected("C1")
        for events in ((loss, Obstacle()), (Obstacle(), loss)):
            with self.subTest(events=events):
                g = Rig(SEGMENT)
                g.auto(local=True)
                r = g.step(*events)
                self.assertIsNone(r.permit)
                self.assertNotIn("AUTO_LOCAL", [e.type for e in r.records])
                self.assertEqual(g.reply().status.state, S.LINK_LOST)
                self.assertEqual(g.s.inhibits, ("LINK_LOST", "BLOCKED"))
                g.step(Connected("C2"))
                g.claim("S2")
                g.step(ChecksPassed())
                g.step(Obstacle())
                self.assertEqual(g.cmd("RESET").reason, "CHECK_REQUIRED")
                self.assertEqual(g.s.state, S.LINK_LOST)
                self.assertEqual(g.s.inhibits, ("LINK_LOST", "BLOCKED"))
                self.assertIsNone(g.r.permit)

    def test_obstacle_supersedes_pending_unlock(self):
        g = Rig(locked=True, start=False)
        g.claim()
        g.step(ChecksPassed())
        self.assertEqual(g.cmd("RESET", confirm_unlock=True).result, "ACCEPTED")
        unlock = g.r.lock_write
        r = g.step(LockResult(unlock.request_id, True), Obstacle())
        self.assertEqual(r.acks[0].result, "ABORTED")
        self.assertIn("STALE_LOCK", r.drops)
        self.assertTrue(r.lock_write.locked)
        self.assertIsNone(r.permit)
        g.step(LockResult(r.lock_write.request_id, True))
        self.assertEqual(g.reply().status.state, S.STOP_LOCKED)
        self.assertEqual(g.s.inhibits, ("STOP_LOCKED", "BLOCKED"))
        self.assertEqual(g.cmd("RESET", confirm_unlock=True).reason, "CHECK_REQUIRED")


class Boundaries(unittest.TestCase):
    def test_stop_before_boot_checks_cannot_bypass_lock_read(self):
        f = Controller("B", mock_max_pwm=.2)
        r = f.step(0, Connected("C"), stop())
        r = f.step(1, StopReply(r.stop.stop_id, "stop_returned"))
        self.assertEqual(r.status.state, S.BOOT)
        self.assertEqual(f.step(2, BootReport(True, True, True)).status.state, S.STOP_LOCKED)

    def test_unreadable_lock_and_failed_write_stay_inhibited(self):
        g = Rig(locked=None, start=False)
        self.assertEqual(g.s.state, S.FAULT)
        g.claim()
        g.step(ChecksPassed())
        self.assertEqual(g.cmd("RESET", confirm_unlock=True).reason, "CHECK_REQUIRED")
        r = g.step(stop(lock=True))
        g.step(LockResult(r.lock_write.request_id, False))
        self.assertEqual(g.r.acks[-1].result, "ABORTED")
        self.assertEqual(g.reply().status.state, S.FAULT)
        self.assertEqual(g.s.inhibits, ("FAULT", "STOP_LOCKED"))

    def test_abort_unlock_and_supersede_stale_success(self):
        g = Rig(locked=True, start=False)
        g.claim()
        g.step(ChecksPassed())
        g.cmd("RESET", confirm_unlock=True)
        old = g.r.lock_write
        r = g.step(LockResult(old.request_id, True), Disconnected("C1"))
        self.assertEqual(r.acks[0].result, "ABORTED")
        self.assertTrue(r.lock_write.locked)
        self.assertNotEqual(r.lock_write.request_id, old.request_id)
        self.assertIn("STALE_LOCK", r.drops)
        g.step(LockResult(r.lock_write.request_id, True))
        self.assertEqual(g.reply().status.state, S.STOP_LOCKED)
        self.assertIn("LINK_LOST", g.s.inhibits)

    def test_no_first_echo_and_timeout_on_mode_confirmation(self):
        g = Rig(start=False)
        g.cmd("CLAIM")
        a = g.cmd("OPEN_RUN", run_id="R1", environment_id="E1", map_version=None)
        self.assertEqual(a.reason, "BAD_SESSION")
        g.step(dt=500)
        self.assertIsNone(g.s.session_id)
        self.assertEqual(g.reply().status.state, S.LINK_LOST)

        g = Rig()
        g.step(dt=450)
        g.cmd("SET_MODE", mode="AUTO")
        r = g.reply(dt=50)
        self.assertEqual(r.acks[-1].result, "ABORTED")
        self.assertEqual(g.s.state, S.LINK_LOST)

    def test_tick_age_rechecked_before_ready(self):
        g = Rig()
        g.echo(400)
        g.cmd("SET_MODE", mode="MANUAL", tick_id=1)
        r = g.reply(dt=100)
        self.assertEqual((r.acks[-1].result, r.acks[-1].reason), ("ABORTED", "STALE_TICK"))
        self.assertEqual(g.s.state, S.STANDBY)

    def test_echo_uses_issuance_time_and_is_strictly_newer(self):
        g = Rig()
        g.step(dt=100)
        echo = Message("link/echo", g.link())
        g.step(echo, dt=249)
        self.assertFalse(g.r.drops)
        self.assertEqual(g.step(echo, dt=1).drops, ("STALE_TICK",))
        self.assertEqual(g.step(dt=249).status.session_id, "S1")
        self.assertIsNone(g.step(dt=1).status.session_id)

    def test_stale_frame_and_motor_horizon(self):
        g = Rig()
        g.ready()
        g.cmd("START_AUTO")
        g.step(g.observation(capture_ms=1), dt=201)
        self.assertIn("STALE_FRAME", g.r.drops)
        g.observe()
        g.observe()
        r = g.step(g.observation(capture_ms=g.t + 10), dt=80)
        self.assertEqual(r.permit.expires_ms, g.t + 130)
        self.assertEqual(g.echo(129).permit, r.permit)
        self.assertIsNone(g.step(dt=1).permit)
        self.assertEqual(g.reply().status.state, S.BLOCKED)

        h = Rig()
        p = h.auto().permit
        self.assertEqual(p.expires_ms, h.t + 180)
        h.step(h.observation(), dt=180)
        self.assertIsNone(h.r.permit)
        self.assertEqual(h.reply().status.state, S.BLOCKED)

    def test_active_path_loss_blocks_internal_reacquisition(self):
        g = Rig()
        g.auto()
        g.observe(False)
        self.assertIsNone(g.r.permit)
        self.assertEqual(g.reply().status.state, S.BLOCKED)
        for _ in range(3):
            self.assertIsNone(g.observe().permit)
        self.assertEqual(g.s.state, S.BLOCKED)

    def test_bad_manual_sample_and_neutral_timeout(self):
        g = Rig()
        g.ready("MANUAL")
        g.send(1, False)
        for change in (dict(throttle=-.1), dict(steering=2), dict(throttle=float("nan")),
                       dict(deadman=1), dict(drive_epoch=True), dict(seq=0)):
            msg = g.sample(2)
            r = g.step(replace(msg, payload=dict(msg.payload, **change)))
            self.assertTrue(r.drops)
            self.assertFalse(r.acks)
            self.assertIsNone(r.permit)
        g.step(dt=150)
        self.assertFalse(g.s.manual_armed)
        self.assertIsNone(g.step(g.sample(2)).permit)

    def test_view_freshness_when_required(self):
        g = Rig(view=True)
        g.ready("MANUAL")
        self.assertFalse(g.send(1, False).status.manual_armed)
        g.step(ViewFrame("B1", 1, g.t))
        g.send(2, False)
        for seq in (3, 4, 5, 6):
            # Capture continues while the GUI keeps displaying frame 1.
            g.step(ViewFrame("B1", seq, g.t))
            self.assertIsNotNone(g.send(seq).permit)
        self.assertEqual(g.r.permit.expires_ms, 350)
        self.assertIsNone(g.send(7).permit)
        self.assertEqual(g.reply().status.state, S.MANUAL_READY)

    def test_manual_camera_deadline_is_independent_of_display(self):
        g = Rig(view=True)
        g.ready("MANUAL")
        g.step(ViewFrame("B1", 1, 0))
        g.send(1, False)
        self.assertEqual(g.send(2).permit.expires_ms, 200)
        g.step(ViewFrame("B1", 1, 150), dt=50)
        self.assertIsNone(g.send(3).permit)
        self.assertEqual(g.s.state, S.STOPPING)

    def test_zero_throttle_forbids_turn_in_place(self):
        g = Rig()
        g.manual()
        r = g.send(3, throttle=0., steering=1.)
        self.assertEqual(r.permit.max_pwm, 0.)
        self.assertEqual(r.permit.seq, 3)
        self.assertIsNone(g.send(4, False).permit)

    def test_stop_priority_duplicates_and_strict_payload(self):
        g = Rig()
        g.auto()
        msg = stop()
        extra = replace(msg, payload=dict(msg.payload, throttle=.1))
        self.assertEqual(g.step(extra).acks[0].reason, "BAD_PAYLOAD")
        self.assertEqual(g.s.state, S.AUTO_ACTIVE)
        r = g.step(g.command("SET_MODE", mode="MANUAL"), msg)
        self.assertIsNone(r.status.pending_mode)
        self.assertEqual(r.acks[0].result, "ACCEPTED")
        self.assertEqual(r.acks[1].result, "REJECTED")
        applied = g.reply().acks[0]
        self.assertEqual(g.s.state, S.STANDBY)
        self.assertEqual(g.s.run_id, "R1")
        g.manual()
        r = g.step(msg)
        self.assertEqual(r.acks[0], applied)
        self.assertIsNone(r.stop)
        self.assertIsNotNone(r.permit)

    def test_run_boundaries_and_release(self):
        g = Rig()
        g.auto()
        g.cmd("END_RUN")
        r = g.reply()
        self.assertIsNone(g.s.run_id)
        self.assertEqual(r.records[-1].type, "RUN_ENDED")
        self.assertEqual(r.records[-1].run_id, "R1")
        self.assertEqual(g.cmd("OPEN_RUN", run_id="R1", environment_id="E1",
                               map_version=None).result, "REJECTED")
        g.cmd("OPEN_RUN", run_id="R2", environment_id="E2", map_version=None)
        self.assertEqual(g.s.run_id, "R2")
        self.assertEqual(g.cmd("SET_MODE", mode="AUTO").reason, "BAD_RUN")
        g.cmd("RELEASE")
        g.reply()
        self.assertIsNone(g.s.session_id)
        self.assertEqual(g.s.run_id, "R2")
        ids = [event.event_id for r in g.history for event in r.records]
        self.assertEqual(len(ids), len(set(ids)))

    def test_checkpoint_requires_exact_preapproval(self):
        g = Rig(SEGMENT)
        g.ready()
        for field, value in (("mission_id", "other"), ("profile_id", "fast"),
                             ("segment_id", "A-C"), ("map_version", "v2"),
                             ("checkpoint_id", "A"), ("max_pwm", .26),
                             ("mission_timeout_ms", 3001), ("max_silence_ms", 901),
                             ("task", "FOLLOW_LINE")):
            self.assertEqual(g.cmd("START_AUTO", **{**checkpoint(), field: value}).result,
                             "REJECTED")
        self.assertEqual(g.s.state, S.AUTO_READY)

    def test_no_restart_after_handover_gap(self):
        g = Rig(SEGMENT)
        p = g.auto(True).permit
        g.step(Disconnected("C1"))
        g.step(dt=p.expires_ms - g.t)
        self.assertIsNone(g.observe().permit)
        self.assertEqual(g.reply().status.state, S.LINK_LOST)

    def test_destination_completion_waits_for_zero(self):
        g = Rig(replace(SEGMENT, is_destination=True))
        g.auto(True)
        r = g.observe(arrived_checkpoint_id="B")
        self.assertFalse(any(e.type == "COMPLETED" for e in r.records))
        r = g.reply()
        self.assertEqual(r.status.state, S.STANDBY)
        self.assertTrue(any(e.type == "COMPLETED" for e in r.records))

    def test_hazard_during_disconnect_beats_local(self):
        g = Rig(SEGMENT)
        g.auto(True)
        r = g.step(Disconnected("C1"), g.observation(sensor_ok=False), dt=20)
        self.assertNotIn("AUTO_LOCAL", [e.type for e in r.records])
        self.assertIsNone(r.permit)
        self.assertEqual(g.reply().status.inhibits, ("FAULT", "LINK_LOST"))

    def test_stop_during_local_accepts_obsolete_context(self):
        g = Rig(SEGMENT)
        g.auto(True)
        g.step(Disconnected("C1"))
        g.observe()
        msg = stop()
        r = g.step(replace(msg, payload=dict(msg.payload, session_id="old", tick_id=0,
                                             expected_rev=0)))
        self.assertEqual(r.acks[0].result, "ACCEPTED")
        self.assertIsNone(r.permit)
        self.assertIn("CANCELLED", [x.type for x in r.records])
        self.assertEqual(g.reply().status.state, S.LINK_LOST)

    def test_expired_output_cannot_migrate_to_local(self):
        g = Rig(SEGMENT)
        g.auto(True)
        for _ in range(21):
            g.observe()
        self.assertEqual(g.r.permit.expires_ms, 500)
        self.assertIsNone(g.step(dt=20).permit)
        self.assertEqual(g.reply().status.state, S.LINK_LOST)

    def test_engine_error_and_unconfirmed_zero(self):
        f = Controller("B")
        r = f.step(0, BootReport(True, False, False))
        self.assertEqual(r.status.state, S.STOPPING)
        r = f.step(1, StopReply(r.stop.stop_id, "failed"))
        self.assertEqual(r.status.inhibits, ("FAULT", "STOP_LOCKED"))
        self.assertEqual(r.status.motor_output, "UNKNOWN")
        self.assertEqual(r.status.physical_stop, "UNKNOWN")
        self.assertIsNone(r.permit)

    def test_unrelated_observations_never_move_or_extend(self):
        g = Rig()
        grant = g.auto().permit
        for change in (dict(boot_id="B2"), dict(run_id="R2"), dict(mission_id="M2"),
                       dict(drive_epoch=g.s.drive_epoch - 1)):
            r = g.observe(**change)
            self.assertEqual(r.drops, ("STALE_CONTEXT",))
            self.assertEqual(r.permit, grant)
        self.assertIsNone(g.step(dt=100).permit)

    def test_start_with_no_approval_and_old_connection_will(self):
        g = Rig()
        g.step(Connected("C2"))
        g.reply()
        g.claim("S2")
        g.step(Disconnected("C1"), ChecksPassed())
        self.assertEqual(g.s.session_id, "S2")
        self.assertEqual(g.cmd("START_AUTO").reason, "WRONG_STATE")
        self.assertEqual(g.cmd("RESET").state, S.STANDBY)
        self.assertIsNone(g.r.permit)

    def test_mission_deadline_and_last_echo_issuance(self):
        for mission_timeout in (420, 3000):
            g = Rig(SEGMENT)
            g.ready()
            g.cmd("START_AUTO", **dict(checkpoint(), mission_timeout_ms=mission_timeout))
            for _ in range(3):
                g.observe()
            g.step(Message("link/echo", g.link()), dt=40)  # tick issued at 60 ms
            g.step(Disconnected("C1"))
            expected = min(mission_timeout, 60 + 900) - 70
            self.assertEqual(g.s.remaining_local_ms, expected - g.t)
            self.assertEqual(g.s.state, S.AUTO_LOCAL)
