"""Projection consistency and isolation of the empirical motion calibration."""
import unittest
from unittest.mock import patch
import numpy as np
from . import floor


class LensTest(unittest.TestCase):
    def test_renderer_coordinates_match_opencv(self):
        import cv2
        y,x = np.indices((224,224))
        uv = np.c_[x.ravel(),y.ravel()].astype(float)
        matrix = np.eye(3)
        matrix[0,0],matrix[1,1] = floor.FOCAL
        matrix[:2,2] = floor.CENTER
        for d in (floor.ODOMETRY_RADIAL,floor.FISHEYE):
            expected = cv2.fisheye.undistortPoints(uv[:,None,:],matrix,np.array(d))
            np.testing.assert_allclose(floor.rays(uv,d),expected[:,0],atol=1e-10,rtol=0.)
        with self.assertRaises(ValueError):
            floor.angle(np.array([.9]),(-1.,0.,0.,0.))

    def test_inverse_on_entire_camera(self):
        y,x = np.indices((224,224))
        q = np.hypot((x-111.5)/floor.FOCAL[0],(y-111.5)/floor.FOCAL[1])
        np.testing.assert_allclose(floor.radius(floor.angle(q)),q,atol=1.e-10)
        self.assertTrue(np.all(np.diff(floor.angle(np.linspace(0,1.15,501)))>0))
        self.assertTrue(np.isfinite(floor.ground(np.array([[111.5,111.5]]))).all())

    def test_map_round_trip_and_coverage(self):
        y,x = np.where(floor.MASK)
        uv = np.c_[floor.U[y,x],floor.V[y,x]]
        self.assertGreater(len(uv),8500)
        self.assertTrue((uv>1).all() and (uv<222).all())
        np.testing.assert_allclose(floor.ground(uv)*floor.PX,np.c_[x-82,y-142],atol=.0001)
        legacy = floor.projector(floor.ODOMETRY_RADIAL)
        self.assertGreater(np.max(abs(legacy[0][y,x]-uv[:,0])),2.)

    def test_map_does_not_recalibrate_motion(self):
        gray = np.random.default_rng(14).integers(0,256,(224,224),dtype=np.uint8)
        with patch.object(floor,"ground",wraps=floor.ground) as project:
            result = floor.relative(gray,gray)
            self.assertIsNotNone(result)
            self.assertEqual(project.call_count,2)
            for call in project.call_args_list:
                self.assertEqual(call.args[1],(0.,0.,0.,0.))
        np.testing.assert_allclose(result,(0,0,0),atol=1.e-5)
