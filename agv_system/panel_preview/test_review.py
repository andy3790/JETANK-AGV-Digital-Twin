"""Offscreen review. All saves go into a temporary directory."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

os.environ["QT_QPA_PLATFORM"]="offscreen"
from PySide6.QtCore import QEvent,QPoint,Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from .model import Drive, PADS, SCENE
from .console import Console


@unittest.skipUnless(SCENE.is_file() or os.getenv("JETANK_PREVIEW_DATA"), "external map required, set JETANK_PREVIEW_DATA")
class Review(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app=QApplication.instance() or QApplication([])

    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.m=Drive(Path(tmp.name))
        self.w=Console(self.m)
        self.w.resize(800,480)
        self.w.show()
        self.w.clock.stop()
        self.app.processEvents()

    def tearDown(self):
        self.w.closing=True
        self.w.close()
        self.app.processEvents()

    def pos(self,key):
        p=self.w.targets[key].center()
        s,x,y=self.w.dimensions()
        return QPoint(round(x+p.x()*s),round(y+p.y()*s))

    def click(self,key):
        self.assertIn(key,self.w.targets)
        QTest.mouseClick(self.w,Qt.LeftButton,pos=self.pos(key))
        self.app.processEvents()

    def test_hold_release(self):
        for key in ("forward","back","left","right"):
            old=(self.m.position,self.m.yaw)
            QTest.mousePress(self.w,Qt.LeftButton,pos=self.pos(key))
            self.assertEqual(self.m.motion,key)
            self.m.tick(.13)
            self.assertNotEqual(old,(self.m.position,self.m.yaw))
            QTest.mouseRelease(self.w,Qt.LeftButton,pos=self.pos(key))
            self.assertEqual(self.m.outputs(),(0.,0.))

    def test_focus_and_lost_update(self):
        QTest.keyPress(self.w,Qt.Key_W)
        self.assertTrue(self.m.motion)
        self.app.sendEvent(self.w,QEvent(QEvent.WindowDeactivate))
        self.assertFalse(self.m.motion)
        self.m.hold("forward")
        self.m.tick(.35)
        self.assertFalse(self.m.motion)
        self.m.hold("forward")
        self.m.online=False
        self.m.tick(.02)
        self.m.online=True
        self.assertFalse(self.m.motion)

    def test_slider_with_scaled_panel(self):
        self.w.resize(1120,672)
        self.app.processEvents()
        self.click("plus")
        self.assertEqual(self.m.pwm,80)
        self.click("slider")
        self.assertEqual(self.m.pwm,70)
        self.click("zone:blue")
        self.click("go")
        self.assertTrue(self.m.approved)
        self.click("minus")
        self.assertFalse(self.m.approved)
        self.assertEqual(self.m.plan["cruise"],.65)

    def test_choose_plan_and_finish(self):
        self.click("zone:blue")
        self.assertFalse(self.m.manual)
        self.assertEqual(self.m.plan["pivot"],"LEFT")
        self.assertFalse(self.m.motion)
        self.click("go")
        self.assertIsNone(self.m.motion)
        self.click("go")
        self.assertEqual(self.m.motion,"pivot")
        for i in range(600):
            self.m.tick(.05)
        self.assertEqual(self.m.nearest,"blue")
        self.assertFalse(self.m.motion)

    def test_fresh_observation_and_restore(self):
        for k in ("library","new","confirm"):
            self.click(k)
        self.assertEqual(self.m.seen,{"home"})
        prev=len(self.m.cells)
        QTest.keyPress(self.w,Qt.Key_Up)
        for i in range(12):
            self.m.tick(.05)
        QTest.keyRelease(self.w,Qt.Key_Up)
        self.assertGreater(len(self.m.cells),prev)
        for k in ("library","save:1","dismiss","auto","loop","go","go"):
            self.click(k)
        for i in range(600):
            self.m.tick(.05)
        self.assertEqual(self.m.seen,set(PADS))
        self.w.repaint()
        for k in ("library","save:2","load:1","positioned"):
            self.click(k)
        self.assertEqual(self.m.seen,{"home"})
        for k in ("library","load:2","origin:green","face:cw","positioned"):
            self.click(k)
        self.assertEqual(self.m.nearest,"green")
        self.assertEqual(self.m.heading,"cw")
        self.assertEqual(self.m.seen,set(PADS))
        self.assertIsNone(self.m.motion)

    def test_cancel_and_stop(self):
        self.click("auto")
        self.click("goal:green")
        self.click("go")
        self.click("go")
        self.click("stop")
        self.assertFalse(self.m.motion)
        self.click("manual")
        self.assertTrue(self.m.manual)
        self.click("records")
        self.click("network")
        QTest.keyPress(self.w,Qt.Key_Left)
        self.assertFalse(self.m.motion)

    def test_window_exit(self):
        self.click("expand")
        self.assertTrue(self.w.isFullScreen())
        QTest.keyClick(self.w,Qt.Key_Escape)
        self.app.processEvents()
        self.assertFalse(self.w.isFullScreen())
        self.click("quit")
        self.click("dismiss_dialog")
        self.assertTrue(self.w.isVisible())
        self.click("quit")
        self.click("confirm")
        self.assertFalse(self.w.isVisible())

    def test_basic_road_runs_without_target_until_stop(self):
        self.click("auto")
        self.assertNotIn("go",self.w.targets)
        self.click("road")
        self.assertEqual(self.m.motion,"road")
        self.assertIsNone(self.m.goal)
        self.assertIsNone(self.m.plan)
        self.assertNotIn("road",self.w.targets)
        for i in range(1000):
            self.m.tick(.05)
            self.assertLessEqual(len(self.m.route),len(self.m.track)+1)
        self.assertGreaterEqual(self.m.laps,2)
        self.assertEqual(self.m.motion,"road")
        self.click("stop")
        self.assertEqual(self.m.outputs(),(0.,0.))
        self.assertFalse(self.m.route)
        self.assertIn("road",self.w.targets)

    def test_clockwise_road_and_interruption(self):
        self.m.relocate("red","cw")
        self.click("auto")
        self.click("road")
        self.assertEqual(self.m.road_step,1)
        self.click("manual")
        self.assertIsNone(self.m.motion)
        self.click("auto")
        self.click("road")
        self.m.online=False
        self.m.tick(.01)
        self.assertFalse(self.m.motion)
        self.m.online=True
        self.m.tick(.01)
        self.assertFalse(self.m.motion)

    def test_inset_is_not_a_target_and_swap_preserves_motion(self):
        self.click("auto")
        self.click("road")
        before=self.w.camera.current
        self.assertIsNotNone(before)
        self.click("swap")
        self.assertTrue(self.w.video_main)
        self.assertNotIn("zone:green",self.w.targets)
        self.assertEqual(self.m.motion,"road")
        for i in range(16):
            self.m.tick(.05)
        self.w.repaint()
        self.assertNotEqual(before,self.w.camera.current)
        self.click("inset")
        self.assertFalse(self.w.video_main)
        self.assertEqual(self.m.motion,"road")
        self.assertIsNone(self.m.goal)
        self.assertIn("zone:green",self.w.targets)

    def test_view_swap_preserves_manual_hold_and_last_image(self):
        QTest.keyPress(self.w,Qt.Key_Up)
        self.click("swap")
        self.assertEqual(self.m.motion,"forward")
        self.assertTrue(self.w.video_main)
        QTest.keyRelease(self.w,Qt.Key_Up)
        self.assertFalse(self.m.motion)
        QTest.keyClick(self.w,Qt.Key_Tab)
        self.app.processEvents()
        self.assertFalse(self.w.video_main)
        previous=self.w.camera.image.cacheKey()
        self.assertFalse(self.w.camera.image.isNull())
        self.m.online=False
        self.w.repaint()
        self.assertFalse(self.w.camera.fresh)
        self.assertEqual(previous,self.w.camera.image.cacheKey())

    def test_approved_trip_keeps_its_own_start(self):
        self.click("zone:blue")
        self.click("go")
        self.click("inset")
        self.assertTrue(self.m.approved)
        self.assertEqual(self.m.goal,"blue")
        self.assertNotIn("road",self.w.targets)
        self.click("clear_plan")
        self.assertIsNone(self.m.goal)
        self.assertFalse(self.m.approved)
        self.assertIn("road",self.w.targets)


if __name__=="__main__":
    unittest.main()
