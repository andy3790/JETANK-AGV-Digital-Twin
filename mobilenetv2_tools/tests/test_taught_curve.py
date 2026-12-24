import math
import numpy as np
from jetank_ml.taught_curve import TaughtNavigator, VisualRoute, upper_view


def test_each_initial_camera_location_advances_in_its_own_frame():
    nav = TaughtNavigator.__new__(TaughtNavigator)
    nav.reset()
    p = np.array([.3, -.1, 0.])
    q = np.array([.5, .2, math.pi/2])
    nav.hypotheses = [{"pose": p}, {"pose": q}]
    nav.pose = p
    nav.transport(dict(x=.02, y=0., yaw=.03))
    np.testing.assert_allclose(p, [.32, -.1, .03])
    np.testing.assert_allclose(q, [.5, .22, math.pi/2+.03])
    nav.reset()
    assert not nav.hypotheses and nav.pose is None


def test_visual_corner_profile_uses_the_taught_traversal_direction():
    a = np.arange(128) * (2*math.pi/128)
    points = .4 * np.column_stack((np.cos(a), np.sin(a)))
    for sign in (1, -1):
        track = points if sign == 1 else np.flip(points, axis=0)
        data = {"0_center": track, "0_target": track, "0_origin": np.zeros(2),
                "0_resolution": .003, "0_atlas": np.zeros((2, 2, 3)), "0_known": np.ones((2, 2))}
        curve = VisualRoute(data, 0)
        k, obs = curve.follow(np.array([.4, 0., sign*math.pi/2]), {})
        assert abs(obs["lateral_m"]) < .001
        assert abs(k-sign/.4) < .15


def test_upper_descriptor_preserves_color_and_image_order():
    im = np.zeros((224, 224, 3), np.uint8)
    im[:16, :16, 1] = 255
    desc = upper_view(im)
    assert desc.shape == (84, 3) and desc[0, 1] == 255 and not desc[1:].any()
