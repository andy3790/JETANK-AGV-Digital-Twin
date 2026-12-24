import numpy as np

from jetank_ml.camera import rays, visible
from jetank_ml.data import visible_route_pixels


def test_visible_road_between_sparse_vertices_is_counted():
    # A short exposed part of the selected road lies between both hidden ends.
    path = [[-1, 0], [1, 0], [1, 1], [-1, 1]]
    cloud = np.array([[-.02, 0, .003], [0, .005, .003], [.02, 0, .003]])
    assert visible_route_pixels(cloud, np.ones(3), np.ones(3), path, .02, .012) == 3
    # Subdividing the same route cannot change whether its visible part counts.
    subdivided = [[-1, 0], [0, 0], [1, 0], [1, 1], [-1, 1]]
    assert visible_route_pixels(cloud, np.ones(3), np.ones(3), subdivided, .02, .012) == 3


def test_other_branch_occluder_missing_depth_and_elevated_surface_are_excluded():
    path = [[-1, 0], [1, 0], [1, 1], [-1, 1]]
    cloud = np.array([[0, .2, .003], [0, 0, .003], [0, 0, .003], [0, 0, .2]])
    assert visible_route_pixels(cloud, np.array([1, 2, 1, 1]), np.array([1, 1, 0, 1]), path, .02, .012) == 0


def test_visibility_diagnostics_distinguish_missing_targets_without_promoting_them():
    cam = dict(fx=100., fy=133., cx=112., cy=112., width=224, height=224, distortion=[0]*4)
    uv = np.array([[100.5, 100.5], [120.5, 120.5], [140.5, 140.5], [160.5, 160.5], [240.5, 100.5]])
    points = np.vstack([rays(uv, cam)*.5, [0, 0, -.5]])
    depth = np.full((224, 224), .5)
    semantic = np.ones((224, 224))
    depth[120, 120] = .2
    depth[140, 140] = 0
    semantic[160, 160] = 2
    seen, pixels, reasons = visible(points, cam, np.eye(4).tolist(), depth, semantic, [1], with_reasons=True)
    assert reasons == ['visible', 'occluded', 'no_depth', 'surface_mismatch', 'outside_image', 'behind_camera']
    assert seen.tolist() == [True, False, False, False, False, False]
    old_seen, old_pixels = visible(points, cam, np.eye(4), depth, semantic, [1])
    np.testing.assert_array_equal(seen, old_seen)
    np.testing.assert_array_equal(pixels, old_pixels)
