import unittest

import cv2
import numpy as np

from .lap import locate, Lap
from .lap_audit import score
from .lap_watch import Feedback
from .lap_window import LapWindow, supervisor
from .route_audit import analyze, corridor


class LapTests(unittest.TestCase):
    course = [(941, 286), (893, 99), (595, 50), (330, 166),
              (320, 263), (271, 407), (401, 558), (718, 564), (926, 480)]

    def drive(self, points):
        lap = Lap()
        now = 0
        for xy in points:
            for _ in range(3):
                lap.observe(now, xy)
                now += .14
        return lap, now

    def test_lap_requires_order_then_return(self):
        l, t = self.drive(self.course)
        self.assertEqual(len(l.history), 8)
        self.assertIsNone(l.final)
        self.assertEqual(l.observe(t, (938, 306)), "seen")
        self.assertEqual(l.observe(t+.14, (938, 284)), "finish")
        self.assertEqual(l.observe(t+1, (921, 270)), "finish")

    def test_missing_crossing_cannot_be_scored(self):
        l, _ = self.drive(self.course[:4]+self.course[5:]+[(944, 280)])
        self.assertEqual(l.final, "missed_gate")
        self.assertEqual(self.drive(self.course[:2]+self.course[:1])[0].final, None)

    def test_camera_loss_or_crossing_infield(self):
        l, t = self.drive(self.course[:1])
        self.assertEqual(l.observe(t, None), "wait")
        self.assertEqual(l.observe(t+.6, None), "lost")
        self.assertEqual(l.observe(t+1, self.course[0]), "lost")
        self.assertEqual(self.drive(self.course[:1]+[(650, 300)])[0].final, "off_course")

    def test_dark_track_and_purple_do_not_count(self):
        frame = np.full((720, 1280, 3), 170, np.uint8)
        cv2.rectangle(frame, (158, 344), (341, 470), (91, 29, 21), -1)
        cv2.rectangle(frame, (230, 54), (922, 602), (17, 17, 12), 20)
        self.assertIsNone(locate(frame))
        cv2.rectangle(frame, (860, 210), (1020, 354), (12, 13, 14), -1)
        a = locate(frame)
        self.assertLess(abs(a[0]-940)+abs(a[1]-282), 6)
        self.assertIsNone(locate(frame, (220, 320)))

    def test_turn_keeps_the_chassis_when_a_track_splits_off(self):
        frame = np.full((720, 1280, 3), 180, np.uint8)
        cv2.rectangle(frame, (150, 370), (304, 570), (12, 13, 14), -1)
        cv2.rectangle(frame, (324, 418), (408, 508), (12, 13, 14), -1)
        self.assertIsNone(locate(frame))
        main = locate(frame, (290, 450))
        self.assertLess(abs(main[0]-227), 4)
        self.assertLess(abs(main[1]-470), 4)
        self.assertIsNone(locate(frame, (590, 415)))

    def test_output_expiry_or_bad_reverse_is_final(self):
        for sample in [(4, 4.06, -.19, .4, 4.13), (4, 4.06, -.15, .3, 4.13),
                       (4, 4.07, .35, .4, 4.21), (3, 4.07, .35, .4, 4.16)]:
            w = LapWindow()
            self.assertTrue(w.accept(3, 4., .3, .3, 4.07))
            self.assertFalse(w.accept(*sample))
            self.assertFalse(w.accept(4, 4.06, .3, .3, 4.13))

    def test_clock_and_supervisor(self):
        self.assertEqual(supervisor("10 seen", 10.2), "seen")
        self.assertEqual(supervisor("10 seen", 9.), "watch_timeout")
        self.assertEqual(supervisor("10 seen", 11.25), "watch_timeout")
        self.assertEqual(supervisor("10 finish", 10.1), "finish")
        w = LapWindow()
        for i in range(850):
            self.assertTrue(w.accept(i+3, 5+i/10., .3, .4, 5.05+i/10.))
        self.assertFalse(w.accept(853, 90., .3, .4, 90.06))

    def test_burst_with_partial_line_and_terminal_update(self):
        rx = Feedback()
        self.assertEqual(rx.read(b"1 seen\n1.2 seen\n1.3 se", 1.4), (1.2, "seen"))
        self.assertEqual(rx.read(b"en\n1.4 finish\n1.5 seen\n", 1.6), (1.4, "finish"))
        self.assertTrue(rx.closed)
        with self.assertRaises(ValueError):
            rx.read(b"1.6 seen\n", 1.8)

    def test_recorded_return_and_observed_finish_are_independent(self):
        run = Lap()
        pos = []
        for xy in self.course + [self.course[0]]:
            for _ in range(2):
                if not run.final:
                    t = len(pos)*.15
                    pos.append((t, xy, run.observe(t, xy), len(run.history)))
        for i in range(6):
            pos.append((len(pos)*.15, (941, 280), "post", 9))
        frames = "PREVIEW 5 tracking (0.4, 0.37) 95.1 3\nPREVIEW 6 tracking (0.4, 0.35) 82.1 4"
        trace = "TRACE " + repr([
            ("stop_returned", "startup", None, None, 1., 0., 0., None),
            ("set_motors_returned", "fresh_command", 5, 2., 2.11, .4, .37, 2.2),
            ("set_motors_returned", "fresh_command", 6, 2.11, 2.21, .4, .35, 2.31),
            ("stop_returned", "worker_exit", 6, 2.11, 2.26, 0., 0., None)])
        result = score(pos, frames, trace)
        self.assertEqual(result["updates"], 2)
        idle = [(0., self.course[0], "seen", 0), (.2, (942, 292), "seen", 0),
                (.4, (941, 281), "seen", 0), (.6, self.course[0], "seen", 0)]
        shifted = idle + [(stamp+10., *rest) for stamp, *rest in pos]
        self.assertAlmostEqual(score(shifted, frames, trace)["first_motion_s"],
                               result["first_motion_s"]+10.)
        self.assertEqual(result["crossing_to_rest_px"], 6)
        self.assertEqual(result["next_return_after_previous_deadline_ms"], [(5, 6, 10.)])
        with self.assertRaises(ValueError):
            score(pos, frames.replace("0.37", "0.35"), trace)
        with self.assertRaises(ValueError):
            score(pos[:-7], frames, trace)

    def test_no_future_or_repeated_heartbeat(self):
        for data in (b"3 seen\n", b"1 seen\n1 seen\n", b"nan seen\n", b"x"*129):
            with self.assertRaises(ValueError):
                Feedback().read(data, 2.)

    def test_corridor_requires_separation_and_coverage(self):
        def samples(x):
            return [(i, (x, y), "seen", 4) for i, y in enumerate(range(250, 301, 10))]
        self.assertIsNone(corridor(samples(318), "green")["observed"])
        self.assertIsNone(corridor(samples(340)[:4], "green")["observed"])
        self.assertIsNone(corridor(samples(340) * 2, "red")["observed"])
        self.assertEqual(corridor(samples(332), "green")["observed"], "LEFT")
        self.assertEqual(corridor(samples(286), "green")["observed"], "STRAIGHT")

    def test_audit_distinguishes_observed_route_from_continuous_near_ink(self):
        plan = "PLAN {'run':'A','green':'LEFT','red':'RIGHT'}\n"
        pos = [(i, (1008, 450-i*10), "seen", 8) for i in range(6)]
        cmd = [("set_motors_returned", "fresh_command", i, i, i+.05, .4, .3, i+.1)
               for i in range(4, 9)]
        rows = [("stop_returned", "startup", None, None, 1., 0., 0., None),
                *cmd, ("stop_returned", "worker_exit", 8, 8, 8.09, 0., 0., None)]
        trace = plan + "TERMINAL finish ['finish',8.07,'8.06 finish']\nTRACE " + repr(rows)
        preview = plan + "".join("ARM {} red RIGHT 1 6 {} 25 65 146 20 61\n".format(i, y)
                                 for i, y in enumerate([201, 201, 181, 216, 216], 4))
        out = analyze(pos, preview, trace, "A")
        self.assertTrue(out["red"]["overhead_match"])
        self.assertFalse(out["red"]["matched"])
        self.assertFalse(out["verified"])
        self.assertEqual(out["decision_to_stop_return_ms"], 20)
        self.assertTrue(analyze(pos, preview.replace("181", "201"), trace, "A")["red"]["matched"])
        with self.assertRaises(ValueError):
            analyze(pos, preview.replace("RIGHT 1", "RIGHT 0"), trace, "A")
        with self.assertRaises(ValueError):
            analyze(pos, preview, trace.replace("8.06 finish", "8.06 seen"), "A")
