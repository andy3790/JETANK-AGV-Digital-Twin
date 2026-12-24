from dataclasses import replace
from pathlib import Path
import unittest

from agv_system.control import BootReport, Controller
from agv_system.transport.contract import (
    CLEAN_START, EDGE, KEEP_ALIVE, Packet, PREFIX, SERVER, SESSION_EXPIRY,
    SUB_OPTIONS, TOPICS, WILL_DELAY,
)

# Independent transcription of v1.1 sections 2-5. None means event-driven.
TABLE = [
    ("cmd/control", SERVER, 1, False, 1, None),
    ("cmd/manual", SERVER, 0, False, None, 50),
    ("cmd/stop", SERVER, 1, False, 1, None),
    ("link/tick", EDGE, 0, False, None, 50),
    ("link/echo", SERVER, 0, False, None, 100),
    ("status/availability", EDGE, 1, True, None, None),
    ("status/state", EDGE, 1, False, None, 1000),
    ("ack", EDGE, 1, False, None, None),
    ("telemetry", EDGE, 0, False, None, 200),
    ("perception", EDGE, 0, False, None, 100),
    ("event", EDGE, 1, False, None, None),
    ("log/batch", EDGE, 1, False, None, None),
    ("log/receipt", SERVER, 1, False, None, None),
]


class Contract(unittest.TestCase):
    def test_table(self):
        self.assertEqual(PREFIX, "jetank/v1/agv/AGV_01/")
        self.assertEqual(set(TOPICS), {row[0] for row in TABLE})
        self.assertEqual((CLEAN_START, KEEP_ALIVE, SESSION_EXPIRY, WILL_DELAY, SUB_OPTIONS),
                         (True, 5, 0, 0, 0x28))
        for name, publisher, qos, retain, expiry, period in TABLE:
            with self.subTest(name=name):
                packet = Packet.make(name, {"한글": 1})
                self.assertEqual((packet.topic, packet.qos, packet.retain, packet.expiry,
                                  TOPICS[name].period_ms),
                                 (PREFIX + name, qos, retain, expiry, period))
                self.assertEqual(packet.read(publisher), {"한글": 1})
                with self.assertRaises(ValueError):
                    packet.read(EDGE if publisher == SERVER else SERVER)
                for change in (dict(qos=1-qos), dict(retain=not retain),
                               dict(topic="other/" + name), dict(expiry=2)):
                    with self.assertRaises(ValueError):
                        replace(packet, **change).read(publisher)

    def test_invalid_wire(self):
        for raw in (b'[]', b'{"x":1,"x":2}', b'{"x":NaN}', b'{"x":1e999}', b'\xff'):
            with self.assertRaises(ValueError):
                Packet(PREFIX + "cmd/control", raw, 1, False, 1).read(SERVER)

    def test_acl(self):
        expected = {(user, "write" if user == source else "read", PREFIX + name)
                    for user in (SERVER, EDGE) for name, source, *_ in TABLE}
        actual = set()
        for line in Path(__file__).with_name("jetank.acl").read_text().splitlines():
            if line.startswith("user "):
                user = line.split()[1]
            elif line:
                kind, action, topic = line.split()
                self.assertEqual(kind, "topic")
                actual.add((user, action, topic))
        self.assertEqual(actual, expected)

    def test_will_and_clean_close(self):
        from agv_system.transport import AgvAdapter
        edge = AgvAdapter(Controller("B"))
        ids = set()
        for now in (0, 1):
            will = edge.prepare()
            offline = will.read(EDGE)
            self.assertEqual(offline, dict(boot_id="B", connection_id=edge.connection_id,
                                           online=False))
            self.assertNotIn(edge.connection_id, ids)
            ids.add(edge.connection_id)
            edge.connected(now, BootReport(False, True, True))
            online, = [p for p in edge.outgoing() if p.name == "status/availability"]
            self.assertEqual(online.read(EDGE), dict(offline, online=True))
            self.assertEqual(edge.offline(), will)
            edge.disconnected(now)
