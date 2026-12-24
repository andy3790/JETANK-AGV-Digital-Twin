"""Local PC playback regression tests. No device or model assets required."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtCore import Qt, QEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication
from . import blender
from .gui import Lab, Player, SYNTHETIC
from .playback import DIRECTIONS, Lap, finish, observations, prepare, DEFAULT


class PlayerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.folder = Path(temp.name)/"합성 기록"
        cls.data = prepare(cls.folder)

    def until(self, check):
        deadline = time.monotonic()+12
        while not check():
            self.app.processEvents()
            time.sleep(.003)
            self.assertLess(time.monotonic(), deadline)

    def window(self, root=None):
        w = Player(root or self.folder)
        self.addCleanup(w.close)
        w.show()
        self.until(lambda: not w.job)
        self.assertIsNotNone(w.lap)
        return w

    def test_refuses_existing_foreign_folder(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            path = root/"index.json"
            path.write_bytes(b'{"source":"external"}')
            (root/"synthetic-scene.json").write_text("{}")
            with self.assertRaises(ValueError):
                prepare(root)
            self.assertEqual(json.loads(path.read_bytes()), {"source":"external"})

    def test_laps_use_every_frame_and_keep_raw_tile(self):
        for direction in DIRECTIONS:
            lap = Lap(self.folder, direction, self.data)
            self.assertEqual(lap.frame, -1)
            self.assertFalse(lap.tile.observed.any())
            lap.playing = True
            self.assertTrue(lap.advance(0))
            self.assertFalse(lap.advance(.01))
            lap.playing = False
            self.assertFalse(lap.advance(30))
            self.assertEqual(lap.frame, 0)
            lap.playing = True
            lap.rate = 2
            self.assertTrue(lap.advance(.045))
            self.assertAlmostEqual(lap.elapsed, .1)
            while not lap.ended:
                self.assertTrue(lap.advance(.1))
            self.assertFalse(lap.playing)
            self.assertEqual([x[0] for x in lap.tile.samples], list(range(241)))
            raw = lap.tile.grid.copy()
            colors = set(observations(lap.tile))
            self.assertEqual(len(colors), 6)
            self.assertIsNone(finish(lap.tile.samples[:12], direction, colors).tile)
            result = finish(lap.tile.samples, direction, colors)
            self.assertEqual(result.status, "closed")
            self.assertLess(result.after, result.before)
            self.assertTrue((lap.tile.grid == raw).all())
            self.assertFalse((result.tile.grid == raw).all())
            self.assertEqual(set(observations(result.tile)), colors)

    def test_controls_offline_and_repeated_switches(self):
        with patch("socket.socket.connect", side_effect=AssertionError("network")) as connect:
            w = self.window()
            w.resize(850, 600)
            w.play.click()
            self.until(lambda: w.lap.frame >= 2)
            w.play.click()
            paused = w.lap.frame
            QTest.qWait(140)
            self.assertEqual(w.lap.frame, paused)
            w.speed.setCurrentIndex(3)
            self.assertEqual(w.lap.rate, 4)
            w.play.click()
            self.until(lambda: w.lap.frame > paused)
            old = w.lap
            w.restart.click()
            self.assertFalse(old.playing)
            self.assertEqual(w.lap.frame, 0)
            w.direction.setCurrentIndex(1)
            self.assertEqual(w.lap.frame, -1)
            self.assertEqual(w.lap.direction, "cw")
            self.assertFalse(w.lap.tile.observed.any())
            w.play.click()
            w.timer.stop()
            while not w.lap.ended:
                w.anchor -= .1
                w.tick()
            self.until(lambda: not w.job)
            self.assertTrue(w.board.corrected)
            w.before.click()
            self.assertFalse(w.board.corrected)
            w.before.click()
            self.assertTrue(w.board.corrected)
            w.play.click()
            self.assertEqual(w.lap.frame, 0)
            self.assertFalse(w.board.corrected)
            w.close()
            self.assertFalse(w.timer.isActive())
            connect.assert_not_called()

    def test_missing_blender_does_not_block_player(self):
        with patch.object(blender, "find_blender", side_effect=RuntimeError):
            w = self.window()
            lab = Lab(w)
            self.assertFalse(lab.open.isEnabled() or lab.run.isEnabled())
            lab.reject()
            w.play.click()
            self.assertTrue(w.lap.playing)
        self.assertIn("--offline-mode", blender.command("blender"))
        self.assertIn("--background", blender.command("blender", self.folder))

    @unittest.skipUnless(SYNTHETIC and DEFAULT.is_dir(), "generate the local Qt sample first")
    def test_proposal_approval_go_save_reload_return(self):
        with TemporaryDirectory() as slots:
            w = self.window(DEFAULT)
            w.play.click()
            w.explore.click()
            self.assertFalse(w.lap.playing)
            panel = w.panel
            self.app.processEvents()
            panel.clock.stop()
            self.addCleanup(lambda: w.panel and w.panel.deleteLater())
            model = panel.m
            model.slots = Path(slots)
            QTest.keyPress(panel, Qt.Key_Up)
            self.assertTrue(model.motion)
            QTest.keyRelease(panel, Qt.Key_Up)
            self.assertFalse(model.motion)
            for name in ("plus", "records", "suggest", "suggested"):
                panel.click(name)
            self.assertGreater(model.pwm, 75)
            self.assertFalse(model.manual or model.approved or model.motion)
            self.assertEqual(model.goal, "blue")
            panel.click("go")
            self.assertTrue(model.approved)
            self.assertFalse(model.motion)
            panel.click("go")
            self.assertTrue(model.motion)
            for _ in range(650):
                model.tick(.05)
            self.assertEqual(model.nearest, "blue")
            self.assertFalse(model.motion)
            for name in ("library", "save:1", "load:1", "positioned"):
                panel.click(name)
            self.assertTrue(model.path(1).is_file())
            self.assertFalse(model.motion)
            panel.click("quit")
            panel.click("confirm")
            QApplication.sendPostedEvents(None, QEvent.DeferredDelete)
            self.until(lambda: w.panel is None)
            self.assertTrue(w.isVisible())
