import sys
import unittest
import math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from geometry import load_config, sample_layout, sample_frame, nearest_path
from reference_map import PHOTO_CORNERS, transform, map_layout
from drive_model import integrate


class ReferenceTests(unittest.TestCase):
    def test_square_rectification(self):
        for p,expected in zip(PHOTO_CORNERS,[(0,0),(1,0),(1,1),(0,1)]):
            q=transform(p)
            self.assertAlmostEqual(q[0],expected[0],places=8)
            self.assertAlmostEqual(q[1],expected[1],places=8)

    def test_routes_make_full_laps_without_duplicate_segments(self):
        for name,points in map_layout(1.0,load_config()['track'].get('path_file'))['routes'].items():
            lengths=[math.dist(a,b) for a,b in zip(points,points[1:]+points[:1])]
            self.assertGreater(min(lengths),1e-8,name)
            self.assertGreater(sum(lengths),2.4,name)
            self.assertLess(max(lengths),.06,name)

    def test_departures_really_leave_the_selected_route(self):
        cfg=load_config()
        for seed in range(60):
            layout=sample_layout(cfg,seed)
            for scenario,sign in [('left_departure',1),('right_departure',-1)]:
                frame=sample_frame(cfg,layout,scenario,seed+7)
                pose=frame['pose']
                error=nearest_path(layout['points'],[pose['x'],pose['y']])[5]
                self.assertGreater(error*sign,cfg['track']['off_track_threshold_m'],(seed,scenario))

    def test_fixed_sensor_profile_across_scenes(self):
        cfg=load_config()
        for seed in range(12):
            self.assertEqual(sample_layout(cfg,seed)['camera'],cfg['camera'])

    def test_skid_steer_signs_deadband_and_saturation(self):
        cfg=load_config()['drive'];pose={'x':0,'y':0,'yaw':0}
        p,_=integrate(pose,(0,0),1,1,1,cfg)
        self.assertGreater(p['x'],0);self.assertAlmostEqual(p['y'],0);self.assertAlmostEqual(p['yaw'],0)
        left,_=integrate(pose,(0,0),-.3,.3,1,cfg)
        right,_=integrate(pose,(0,0),.3,-.3,1,cfg)
        self.assertGreater(left['yaw'],0);self.assertLess(right['yaw'],0)
        dead,_=integrate(pose,(0,0),.05,.05,1,cfg)
        self.assertEqual(dead,pose)
        clamped,_=integrate(pose,(0,0),3,3,1,cfg)
        self.assertEqual(clamped,p)


if __name__=='__main__':unittest.main()
