"""Elapsed-time and held-key contracts; ordinary Python, no robot connection."""
import json
import math
import sys
import unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from drive_model import KeyboardDrive,motor_target

CFG=json.loads((ROOT/'config.json').read_text(encoding='utf-8'))['drive']
POSE={'x':0.,'y':0.,'yaw':0.}


class DriveContracts(unittest.TestCase):
    def move(self,keys,seconds=1.,dt=.02):
        drive=KeyboardDrive();pose=dict(POSE)
        for key in keys:drive.event(key,'PRESS')
        for i in range(round(seconds/dt)+1):pose=drive.step(pose,i*dt,.12,math.pi/2,CFG)
        return drive,pose

    def test_forward_reverse_and_arrows(self):
        for keys,sign in [(('W',),1),(('UP_ARROW',),1),(('S',),-1),(('DOWN_ARROW',),-1)]:
            _,pose=self.move(keys)
            self.assertGreater(sign*pose['x'],.08)
            self.assertAlmostEqual(pose['y'],0);self.assertAlmostEqual(pose['yaw'],0)

    def test_rotation_and_combined_keys(self):
        for key,sign in [('A',1),('D',-1),('LEFT_ARROW',1),('RIGHT_ARROW',-1)]:
            _,pose=self.move((key,))
            self.assertGreater(sign*pose['yaw'],1.)
            self.assertAlmostEqual(pose['x'],0);self.assertAlmostEqual(pose['y'],0)
            _,curve=self.move(('W',key))
            self.assertGreater(curve['x'],0);self.assertGreater(sign*curve['y'],0)

    def test_release_only_one_alias_or_motion(self):
        drive,_=self.move(('W','UP_ARROW','A'))
        drive.event('W','RELEASE')
        left,right=drive.commands(.12,math.pi/2,CFG)
        self.assertGreater(right,left)
        drive.event('A','RELEASE')
        left,right=drive.commands(.12,math.pi/2,CFG)
        self.assertAlmostEqual(left,right);self.assertGreater(left,0)
        drive.event('UP_ARROW','RELEASE')
        self.assertEqual(drive.velocities,(0.,0.))
        self.assertEqual(drive.step(POSE,2,.12,math.pi/2,CFG),POSE)

    def test_space_and_focus_clear(self):
        drive,pose=self.move(('W','A'))
        drive.clear(block_held=True)
        drive.event('W','PRESS')
        self.assertFalse(drive.keys)
        drive.event('W','RELEASE');drive.event('W','PRESS')
        self.assertEqual(drive.keys,{'W'})
        drive.clear()  # focus-loss path: zero velocity, restart the elapsed clock
        self.assertEqual(drive.velocities,(0.,0.))
        self.assertEqual(drive.step(pose,40,.12,math.pi/2,CFG),pose)

    def test_elapsed_time_and_delay_cap(self):
        _,a=self.move(('W',),dt=.01);_,b=self.move(('W',),dt=.02)
        # Existing dynamics uses <=10 ms numerical integration steps.
        self.assertAlmostEqual(a['x'],b['x'],delta=.0002)
        drive,pose=self.move(('W',))
        moved=drive.step(pose,10,.12,math.pi/2,CFG)
        self.assertLessEqual(moved['x']-pose['x'],.12*.05+1e-8)
        self.assertGreater(drive.discarded_time_s,8.)

    def test_slow_and_saturation(self):
        _,normal=self.move(('W',));_,slow=self.move(('W','LEFT_SHIFT'))
        self.assertAlmostEqual(slow['x']/normal['x'],.25)
        drive=KeyboardDrive();drive.event('W','PRESS');drive.event('A','PRESS')
        left,right=drive.commands(.25,math.pi,CFG)
        self.assertLessEqual(max(abs(left),abs(right)),1.)
        vl=motor_target(left,CFG['left_gain'],CFG);vr=motor_target(right,CFG['right_gain'],CFG)
        self.assertAlmostEqual((vr-vl)/CFG['effective_track_separation_m']/((vl+vr)/2),math.pi/.25)


if __name__=='__main__':unittest.main()
