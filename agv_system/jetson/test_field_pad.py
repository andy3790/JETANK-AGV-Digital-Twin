"""No JetBot driver imports or hardware IO. Exercise the final output boundary."""
import json
import unittest
from unittest.mock import Mock

from agv_system.control import Disconnected, Message, State
from agv_system.edge import MotorDouble
from agv_system.edge.demo import Scenario
from agv_system.edge.motor import PAD_SIGNS, local_stop
from .field_pad import FieldPort, Tracks, check_output


class InMemoryLink:
    def __init__(self, tracks):
        self.tracks = tracks

    def sendall(self, raw):
        self.reply = self.tracks.accept(json.loads(raw.decode())).encode()

    def recv(self, size):
        return self.reply


class FieldTests(unittest.TestCase):
    def scenario(self):
        s = Scenario(mock_pad=True, ceiling=1., motor=MotorDouble(auto_reply=False))
        self.addCleanup(s.service.close)
        self.robot = Mock()
        self.tracks = Tracks(self.robot, lambda: s.now)
        self.port = FieldPort(s.service, s.motor, InMemoryLink(self.tracks), lambda: False)
        real_step = s.step

        def step(ms, *events):
            cycle = real_step(ms, *events)
            self.assertTrue(self.port.apply(cycle))
            return cycle
        s.step = step
        return s

    def test_pad_directions_release_and_link_loss(self):
        for direction, signs in PAD_SIGNS.items():
            s = self.scenario()
            s.mode(60, "MANUAL")
            s.step(70)
            s.frame(100, 1)
            s.step(101, s.manual(1, 1))
            s.frame(150, 2)
            packet = s.manual(2, 2, .75, 0., True)
            press = Message(packet.topic, dict(packet.payload, mock_motion=direction))
            self.robot.set_motors.assert_not_called()
            s.step(151, press)
            self.robot.set_motors.assert_called_once_with(*[.13*v for v in signs])
            self.robot.stop.reset_mock()
            event = s.manual(3, 2) if direction != "back" else Disconnected("C")
            s.step(165, event)
            self.robot.stop.assert_called_once()
            self.assertEqual(s.status.state, State.STOPPING)
            self.assertEqual(s.status.motor_output, "UNKNOWN")
            s.step(175)
            self.assertEqual(s.status.motor_output, "ZERO_CONFIRMED")
            s.step(180, press)
            self.assertEqual(self.robot.set_motors.call_count, 1)

    def test_auto_streak_and_stop(self):
        s = self.scenario()
        s.auto(speed=.75)
        s.frame(100, 1)
        s.frame(120, 2)
        self.robot.set_motors.assert_not_called()
        s.frame(140, 3)
        self.robot.set_motors.assert_called_once_with(.375, .75)
        s.step(160, local_stop("OPERATOR_STOP"))
        self.assertIsNone(self.tracks.until)
        s.step(170)
        self.assertEqual(s.status.state, State.STANDBY)

    def test_deadline_is_absolute_no_same_epoch_restart(self):
        s = self.scenario()
        t = self.tracks
        t.accept(["stop", 1])
        s.now = 140
        self.assertEqual(t.accept(["run", 2, 1, 100, 151, "forward", .75, .4, .4]), "applied")
        s.now = 151
        self.assertEqual(t.accept(["run", 2, 2, 140, 200, "forward", .75, .4, .4]), "expired")
        self.assertEqual(self.robot.set_motors.call_count, 1)
        self.assertIsNone(t.until)
        self.assertEqual(t.accept(["stop", 3]), "zero")
        self.assertEqual(t.accept(["run", 4, 1, 100, 150, "forward", .75, .4, .4]), "expired")

    def test_no_initial_motion_no_replay_and_no_reverse_on_road_outside_envelope(self):
        s = self.scenario()
        t = self.tracks
        s.now = 140
        cmd = ["run", 2, 1, 100, 200, "left", .75, -.4, .4]
        with self.assertRaises(ValueError):
            t.accept(cmd)
        t.accept(["stop", 1])
        t.accept(cmd)
        with self.assertRaises(ValueError):
            t.accept(cmd)
        with self.assertRaises(ValueError):
            t.accept(["run", 2, 2, 120, 200, "right", .75, .4, -.4])
        check_output("road", .75, -.18, .5)
        for kind, l, r in [("road", -.19, .5), ("road", -.1, -.2), ("road", .8, 0.),
                            ("left", .5, -.5), ("right", .4, -.5), ("back", float("nan"), -.5)]:
            with self.assertRaises(ValueError):
                check_output(kind, .75, l, r)

    def test_failed_stop_never_acknowledged(self):
        s = self.scenario()
        self.robot.stop.side_effect = OSError("stop failed")
        with self.assertRaises(OSError):
            s.mode(60, "MANUAL")
        self.assertEqual(s.status.motor_output, "UNKNOWN")
        s.step(361)
        self.assertEqual(s.status.state, State.FAULT)
        self.assertEqual(s.status.motor_output, "UNKNOWN")

    def test_simulated_ack_forbidden(self):
        with self.assertRaises(ValueError):
            FieldPort(None, MotorDouble(), None, None)
