import math
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from geometry import load_config, collides, swept_actions, nearest_path, advance_path, sample_layout, sample_frame, initial_pose_clear


class GeometryTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config()
        self.pose = dict(x=0,y=0,yaw=0)

    def test_blocked_front_and_clear_sides_are_not_object_presence(self):
        obstacle = dict(shape="cylinder",x=0.45,y=0,radius=0.02)
        self.assertTrue(swept_actions(self.pose,[obstacle],self.config)["left"])
        self.assertFalse(swept_actions(self.pose,[obstacle],self.config)["straight"])
        obstacle["y"] = 0.8
        self.assertTrue(all(swept_actions(self.pose,[obstacle],self.config).values()))

    def test_hidden_front_obstacle_still_counts_geometrically(self):
        objects = [dict(shape="box",x=0.40,y=0,yaw=0,length=0.02,width=0.02)]
        self.assertFalse(swept_actions(self.pose,objects,self.config)["straight"])

    def test_black_floor_decoy_is_not_a_collision(self):
        obj = dict(shape="box",x=0.25,y=0,yaw=0,length=0.2,width=0.2,collidable=False)
        self.assertTrue(all(swept_actions(self.pose,[obj],self.config).values()))

    def test_rotated_rectangle_collision(self):
        obj = dict(shape="box",x=0.17,y=0,yaw=math.pi/4,length=0.15,width=0.15)
        self.assertTrue(collides(self.pose,[obj],self.config["robot"]))
        obj["x"] = 0.5
        self.assertFalse(collides(self.pose,[obj],self.config["robot"]))

    def test_camera_in_front_of_chassis_must_start_outside_solids(self):
        obj=dict(shape='box',x=.20,y=0,yaw=0,length=.03,width=.04,height=.18)
        self.assertFalse(collides(self.pose,[obj],self.config['robot']))
        self.assertFalse(initial_pose_clear(self.pose,[obj],self.config))
        obj['height']=.02  # Low geometry below the lens must not reject this pose.
        self.assertTrue(initial_pose_clear(self.pose,[obj],self.config))

    def test_path_projection_and_lookahead(self):
        points = [[0,0],[2,0],[2,2],[0,2]]
        nearest = nearest_path(points,[0.5,0.3])
        self.assertAlmostEqual(nearest[5],0.3)
        self.assertEqual(advance_path(points,nearest[1],nearest[2],0.75),[1.25,0.0,0.003])

    def test_seed_repeatability_and_departure_direction(self):
        a,b = sample_layout(self.config,42),sample_layout(self.config,42)
        self.assertEqual(a,b)
        for scenario,sign in (("left_departure",1),("right_departure",-1)):
            frame = sample_frame(self.config,a,scenario,43)
            self.assertEqual(frame,sample_frame(self.config,a,scenario,43))
            p = frame["pose"]
            distance = nearest_path(a["points"],[p["x"],p["y"]])[5]
            self.assertGreater(distance*sign,self.config['track']['off_track_threshold_m'])
            self.assertFalse(collides(p,frame["objects"],self.config["robot"]))


if __name__ == "__main__":
    unittest.main()
