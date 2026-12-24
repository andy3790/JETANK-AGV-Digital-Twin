import unittest
from unittest.mock import Mock, call
from .pivot import pivot


class PivotTests(unittest.TestCase):
    def test_directions_stop_and_duration(self):
        for direction in ("LEFT", "RIGHT"):
            robot, wait = Mock(), Mock()
            result = pivot(robot, direction, Mock(side_effect=[1., 1.02, 1.63]), wait)
            self.assertEqual(result, (direction, 1., 1.02, 1.63))
            self.assertEqual(robot.mock_calls, [getattr(call, direction.lower())(.30), call.stop()])
            self.assertAlmostEqual(wait.call_args.args[0], .58)

    def test_invalid_direction_never_starts(self):
        robot = Mock()
        with self.assertRaises(ValueError):
            pivot(robot, "invalid")
        self.assertFalse(robot.mock_calls)

    def test_failure_or_timeout_stops(self):
        for delay in (0., .7):
            robot = Mock()
            if not delay:
                robot.left.side_effect = OSError()
            with self.assertRaises((OSError, TimeoutError)):
                pivot(robot, "LEFT", Mock(side_effect=[1., 1.+delay]), Mock())
            robot.stop.assert_called_once_with()

    def test_late_stop_aborts_sequence(self):
        robot = Mock()
        with self.assertRaises(TimeoutError):
            pivot(robot, "RIGHT", Mock(side_effect=[1., 1.02, 1.9]), Mock())
        robot.stop.assert_called_once_with()
