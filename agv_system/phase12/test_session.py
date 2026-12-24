from pathlib import Path
import tempfile
import unittest

from .agent import proof
from .course import plan
from .session import Mission


class SessionTests(unittest.TestCase):
    def setUp(self):
        self.m = m = Mission("unit", 0, False)
        for i in range(1, 4):
            m.position(i*.1, i*.1, i, [943, 270])
        self.assertEqual(m.phase, "ready")
        self.spec = plan("orange")

    def send(self, op, now=.45, **extra):
        s = self.m.report(now)
        self.m.command(dict(dict(op=op, session=s["session"], owner="a"*32,
                                 seq=s["seq"], token=s["token"], spec=self.spec), **extra), now)

    def launch(self):
        self.send("reserve")
        self.send("start", .5)
        self.assertEqual(self.m.phase, "driving")

    def test_session_binding_stale_and_changed(self):
        self.send("reserve", session="expired")
        self.send("reserve", seq=0)
        self.send("start")
        self.assertEqual(self.m.phase, "ready")
        self.send("reserve")
        self.send("start", token="stale")
        self.send("start", owner="b"*32)
        self.assertEqual(self.m.phase, "reserved")
        self.send("start", spec=plan("home"))
        self.assertEqual(self.m.phase, "stopped")
        self.send("start")
        self.assertIsNone(self.m.trip)

    def test_stop_and_echo_expire_without_resume(self):
        self.launch()
        for i in range(4, 15):
            stamp = .2+i*.12
            self.m.position(stamp, stamp, i, [944, 268])
        self.assertEqual(self.m.reason, "link")
        self.send("echo", 2)
        self.assertEqual(self.m.phase, "stopping")
        self.m.returned(2, True, "link")
        self.assertEqual(self.m.phase, "stopped")

    def test_no_duplicate_position_credit(self):
        self.launch()
        self.m.position(.8, .8, 3, [944, 268])
        self.m.tick(1)
        self.assertEqual(self.m.reason, "lost")

    def test_late_cancel_beats_arrival(self):
        self.launch()
        self.m.stop("finish", .55)
        self.send("stop", .60)
        self.m.returned(.7, True, "finish")
        self.assertEqual(self.m.phase, "stopped")

    def test_zero_proof_and_rest(self):
        self.launch()
        for i in range(4, 12):
            t = .6+(i-4)*.12
            self.m.position(t, t, i, [940-(i-3)*37, max(50, 270-(i-3)*57)])
        self.m.position(1.45, 1.45, 12, [630, 52])
        self.m.position(1.50, 1.50, 13, [622, 52])
        self.assertEqual(self.m.reason, "finish")
        self.m.returned(1.52, True, "finish")
        self.assertEqual(self.m.phase, "verifying")
        for i in range(14, 19):
            t = 1.6+(i-14)*.14
            self.m.position(t, t, i, [620, 52])
        self.assertEqual(self.m.phase, "arrived")

    def test_late_second_target_sample_does_not_restore_arrival(self):
        # The Qt field run lost its position deadline after one in-box point.
        self.launch()
        for i in range(4, 12):
            t = .6+(i-4)*.12
            self.m.position(t, t, i, [940-(i-3)*37, max(50, 270-(i-3)*57)])
        self.m.position(1.45, 1.45, 12, [630, 52])
        self.assertEqual(self.m.trip.hits, 1)
        self.send("echo", 1.5)
        self.m.position(2.06, 1.95, 13, [622, 52])
        self.assertEqual((self.m.phase, self.m.reason), ("stopping", "lost"))
        self.m.returned(2.1, True, "lost")
        for i in range(14, 20):
            t = 2.2+(i-14)*.14
            self.m.position(t, t, i, [620, 52])
        self.assertEqual((self.m.phase, self.m.zero), ("stopped", True))

    def test_no_false_arrival(self):
        self.launch()
        self.m.stop("finish", .6)
        self.m.returned(.65, False, "finish")
        self.assertEqual((self.m.phase, self.m.zero), ("failed", False))

    def test_real_worker_proof(self):
        a = ("stop_returned", "startup", None, None, 1, 0., 0., None)
        b = ("set_motors_returned", "fresh_command", 3, 1, 1.1, .3, .4, 1.2)
        c = ("stop_returned", "worker_exit", 3, 1, 1.15, 0., 0., None)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"motor.log"
            for rows, ok in [([a,b,c], True), ([a,b], False), ([a,c], False), ([a,b,b], False)]:
                p.write_text("TRACE " + repr(rows))
                self.assertEqual(proof(p), ok)
