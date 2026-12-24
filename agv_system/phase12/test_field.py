import json
from pathlib import Path
import socket
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from .agent import Field, serve
from .course import plan
from .session import Mission


class FieldTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.prefix = str(Path(tmp.name)/"unit")
        field = self.field = Field.__new__(Field)
        field.prefix = self.prefix
        field.watch = Path(self.prefix+".watch")
        field.proc = field.sent = None
        field.resume,field.paired = None,False
        field.terminal = False
        field.start = Mock()
        m = self.m = Mission("unit", 0, True)
        for seq in range(1, 4):
            self.sample(seq, [942, 272])
        self.spec = plan("orange")
        self.command("reserve", .42)
        self.command("start", .45)
        self.assertEqual(m.phase, "driving")

    def sample(self, n, pt):
        ts = n*.13
        Path(self.prefix+".xy").write_text(json.dumps([ts, n, pt]))
        with patch("agv_system.phase12.agent.time.monotonic", return_value=ts+.01):
            self.field.pump(self.m, ts+.01)

    def command(self, op, now):
        s = self.m.report(now)
        self.m.command(dict(session=s["session"], token=s["token"], op=op,
                            spec=self.spec, owner="a"*32, seq=s["seq"]), now)

    def test_no_launch_after_immediate_stop(self):
        self.command("stop", .48)
        self.sample(4, [942, 269])
        self.field.start.assert_not_called()
        self.assertEqual(self.m.phase, "stopped")
        self.assertIsNone(self.m.zero)

    def test_local_watch_ignores_overhead_and_latches_echo_timeout(self):
        self.sample(4, [942, 269])
        self.field.start.assert_called_once()
        self.field.proc = Mock()
        self.field.proc.poll.return_value = None
        self.assertEqual(self.field.watch.read_text(), "0.45 seen")
        self.command("echo", .55)
        self.sample(5, None)
        self.assertEqual(self.field.watch.read_text(), "0.55 seen")
        self.field.pump(self.m, 1.5)
        self.assertEqual(self.m.phase, "driving")
        self.assertIsNone(self.m.point)
        self.field.pump(self.m, 1.81)
        self.assertTrue(self.field.watch.read_text().endswith(" link"))
        self.sample(16, [940, 260])
        self.assertTrue(self.field.watch.read_text().endswith(" link"))
        self.field.start.assert_called_once()

    def test_connect_retry_only_before_subscription(self):
        client = Mock()
        client.connect.side_effect = [socket.timeout(), None]
        client.loop.return_value = 7
        with self.assertRaises(ConnectionError):
            serve(client, "localhost", self.m, self.field)
        self.assertEqual(client.connect.call_count, 2)
        self.assertEqual(client.loop.call_count, 1)

    def test_old_plan_or_retained_start_does_not_drive(self):
        m = Mission("X", 0, False)
        client = Mock()
        client.loop.return_value = 7
        with self.assertRaises(ConnectionError):
            serve(client, "localhost", m, self.field)
        for n in range(1, 4):
            m.position(n*.1, n*.1, n, [942, 272])
        packet = dict(op="reserve", session=m.session, owner="b"*32,
                      seq=m.report(.4)["seq"], spec=self.spec)
        msg = SimpleNamespace(payload=json.dumps(packet).encode(), qos=1,
                              topic="jetank/field/v2/replay/cmd", retain=True)
        with patch("agv_system.phase12.agent.time.monotonic", return_value=.41):
            client.on_message(None, None, msg)
            self.assertEqual(m.phase, "ready")
            msg.retain = False
            msg.topic = "jetank/field/v2/live/cmd"
            client.on_message(None, None, msg)
            self.assertEqual(m.phase, "ready")
            msg.topic = "jetank/field/v2/replay/cmd"
            client.on_message(None, None, msg)
            self.assertEqual(m.phase, "reserved")
