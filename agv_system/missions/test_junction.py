"""Causal branch selection and exit evidence on synthetic 224px BGR sequences."""

import unittest

import cv2
import numpy as np

from agv_system.edge import Frame, Steering
from agv_system.missions import JunctionSelector
from agv_system.missions.test_runner import Run

LANE = Steering(True, (.38, .4), "test")


def fork(*xs):
    img = np.full((224, 224, 3), 195, np.uint8)
    cv2.line(img, (112, 223), (112, 150), (35,)*3, 11)
    for x in xs:
        cv2.line(img, (112, 150), (x, 40), (35,)*3, 11)
    return img


THREE = fork(52, 112, 172)


def sample(selector, i, img=THREE, lane=LANE):
    return selector.step(Frame("B", i, i*50, img), i*50+1, lane)


class JunctionTests(unittest.TestCase):
    def test_three_directions_on_same_sequence(self):
        preview = {}
        for direction in ("LEFT", "STRAIGHT", "RIGHT"):
            s = JunctionSelector(direction)
            steps = [sample(s, i) for i in range(1, 4)]
            self.assertEqual([d.phase for d in steps], ["ENTRY", "CONFIRMED", "SELECTED"])
            self.assertFalse(any(w for d in steps[:2] for w in d.preview_pwm))
            final = steps[-1]
            self.assertEqual(final.selected.direction, direction)
            self.assertEqual(len(final.candidates), 3)
            self.assertIn(final.selected, final.candidates)
            self.assertLessEqual(max(final.preview_pwm), .18)
            preview[direction] = final.preview_pwm
        self.assertLess(*preview["LEFT"])
        self.assertEqual(*preview["STRAIGHT"])
        self.assertGreater(*preview["RIGHT"])

    def test_exit_requires_continuity_and_three_new_frames(self):
        for command, xs in [("LEFT", (74, 96, 112)), ("STRAIGHT", (112,)*3),
                            ("RIGHT", (150, 128, 112))]:
            s = JunctionSelector(command)
            for i in range(1, 4):
                sample(s, i)
            exits = [sample(s, i, fork(x)) for i, x in enumerate(xs, 4)]
            self.assertEqual([d.phase for d in exits], ["REACQUIRING"]*2 + ["REACQUIRED"])
            self.assertFalse(any(w for d in exits for w in d.preview_pwm))
            self.assertEqual(sample(s, 7), exits[-1])

    def test_missing_ambiguous_and_unsupported_no_fallback(self):
        for command, img, why in [
                (None, THREE, "NO_COMMAND"),
                ("BACK", THREE, "UNSUPPORTED_DIRECTION"),
                ("RIGHT", fork(52, 112), "UNSUPPORTED_DIRECTION"),
                ("STRAIGHT", fork(52, 172), "UNSUPPORTED_DIRECTION"),
                ("LEFT", fork(112, 172), "UNSUPPORTED_DIRECTION"),
                ("LEFT", fork(28, 65, 112), "AMBIGUOUS_BRANCH"),
                ("STRAIGHT", fork(89, 112), "AMBIGUOUS_BRANCH"),
                ("RIGHT", fork(172), "FORK_NOT_TRAVERSED")]:
            s = JunctionSelector(command)
            decision = sample(s, 1, img)
            self.assertEqual((decision.phase, decision.reason), ("ABORTED", why))
            self.assertEqual(sample(s, 2), decision)
            self.assertIsNone(decision.selected)
            self.assertFalse(any(decision.preview_pwm))

    def test_disconnected_line_or_changed_candidates(self):
        broken = THREE.copy()
        broken[67:69] = 195
        self.assertEqual(sample(JunctionSelector("LEFT"), 1, broken).reason, "AMBIGUOUS_GEOMETRY")
        parallel = fork(112)
        cv2.line(parallel, (66, 200), (66, 40), (30,)*3, 10)
        self.assertEqual(sample(JunctionSelector("LEFT"), 1, parallel).reason, "AMBIGUOUS_GEOMETRY")
        s = JunctionSelector("LEFT")
        sample(s, 1)
        self.assertEqual(sample(s, 2, fork(52, 112)).reason, "CANDIDATES_CHANGED")
        s = JunctionSelector("STRAIGHT")
        sample(s, 1)
        sample(s, 2)
        self.assertEqual(sample(s, 3, fork(112)).reason, "NOT_SELECTED")

    def test_loss_wrong_exit_or_reentry_cannot_reacquire(self):
        for case in ("wrong_arm", "lost", "stale", "gap", "boot", "back", "timeout", "no_pwm"):
            s = JunctionSelector("LEFT")
            for i in range(1, 4):
                sample(s, i)
            if case == "wrong_arm":
                d = sample(s, 4, fork(112))
                self.assertEqual(d.reason, "WRONG_EXIT")
            elif case == "lost":
                d = sample(s, 4, lane=Steering(False, None, "lost"))
            elif case == "stale":
                d = s.step(Frame("B", 4, 200, THREE), 400, LANE)
            elif case == "gap":
                d = sample(s, 7)
            elif case == "boot":
                d = s.step(Frame("C", 4, 200, THREE), 201, LANE)
            elif case == "back":
                sample(s, 4, fork(74))
                d = sample(s, 5)
            elif case == "timeout":
                for i in range(4, 32):
                    d = sample(s, i)
                self.assertEqual(d.reason, "JUNCTION_TIMEOUT")
            else:
                d = sample(s, 4, lane=Steering(True, None, "reacquire"))
            self.assertEqual(d.phase, "ABORTED")
            self.assertFalse(any(d.preview_pwm))
            self.assertEqual(sample(s, 32), d)
            self.assertEqual(sample(JunctionSelector("LEFT"), 1).phase, "ENTRY")

    def test_single_route_never_runs_default_branch(self):
        r = Run()
        self.addCleanup(r.runner.close)
        r.begin()
        for _ in range(3):
            r.frame()
        self.assertTrue(any(r.motor.pwm))
        step = r.frame(image=THREE)
        self.assertEqual(step.phase, "STOPPING")
        self.assertFalse(any(w for c in step.cycles for out in c.outputs for w in out.pwm))
        self.assertEqual(r.step(r.now+1).event.reason, "UNPLANNED_FORK")
