import math

import numpy as np
import pytest
import torch
from PIL import Image

from jetank_ml.camera import rays
from jetank_ml.common import ROOT, contract, digest, output_names, read_jsonl, write_json
from jetank_ml.controller import choose, select_candidate
from jetank_ml.data import apply_annotations, base_row, save_manifest, validate
from jetank_ml.learning import FrameDataset, metrics, no_regression
from jetank_ml.losses import multitask_loss
from jetank_ml.model import SharedModel, save_checkpoint, load_checkpoint
from jetank_ml.pixel_targets import row_targets, pixel_route_labels


@pytest.fixture
def pixels():
    return contract(ROOT / 'configs/contract_pixel_v3.json')


def camera(angle=0):
    cam = dict(width=224, height=224, fx=120., fy=120., cx=112., cy=112., distortion=[0.] * 4)
    c, s = math.cos(angle), math.sin(angle)
    transform = np.array([[c, s, 0, 0], [s, -c, 0, 0], [0, 0, -1, 1], [0, 0, 0, 1.]])
    yy, xx = np.indices((224, 224))
    ray = rays(np.c_[xx.ravel() + .5, yy.ravel() + .5], cam)
    depth = (.997 / ray[:, 2]).reshape(224, 224)
    return cam, transform, depth, np.ones((224, 224), dtype=np.uint8)


@pytest.mark.parametrize('angle', [0, math.pi])
def test_pixel_targets_bidirectional_and_fixed_rows(pixels, angle):
    cam, transform, depth, semantic = camera(angle)
    path = [[.15, -3], [.15, 3], [3, 3], [3, -3]]
    a, masks, _ = pixel_route_labels(path, cam, transform, depth, semantic, pixels)
    b, other_masks, _ = pixel_route_labels(path[::-1], cam, transform, depth, semantic, pixels)
    assert masks == other_masks == [True] * 3
    np.testing.assert_allclose(a, b, atol=.001)
    np.testing.assert_allclose(np.asarray(a)[:, 1], pixels['waypoint_rows_px'])


def test_occlusion_masks_coordinates_without_switching_branch(pixels):
    cam, transform, depth, semantic = camera()
    path = [[.15, -3], [.15, 3], [3, 3], [3, -3]]
    a, _, _ = pixel_route_labels(path, cam, transform, depth, semantic, pixels)
    u, v = np.floor(a[0]).astype(int)
    depth[v, u] *= .5
    semantic[v, u] = 2
    b, masks, reasons = pixel_route_labels(path, cam, transform, depth, semantic, pixels)
    assert b[0] is None and masks == [False, True, True] and reasons[0] == 'occluded'
    np.testing.assert_allclose(b[1:], a[1:])


def test_route_cannot_jump_across_an_image_exit(pixels):
    cam, transform, _, _ = camera()
    # Near branch exits right before the mid row, then re-enters far away.
    path = [[0, -3], [0, -.65], [4, -.4], [4, 4], [0, 4], [0, .3], [-4, .3], [-4, -3]]
    targets = row_targets(path, cam, transform, pixels['waypoint_rows_px'])
    assert targets[0] is not None and targets[1:] == [None, None]


def test_curved_route_follows_one_branch(pixels):
    cam, transform, depth, semantic = camera()
    path = [[-.25, -3], [-.25, -.5], [.25, .5], [.25, 3], [3, 3], [3, -3]]
    uv, masks, _ = pixel_route_labels(path, cam, transform, depth, semantic, pixels)
    assert masks == [True] * 3
    assert uv[0][0] < uv[1][0] < uv[2][0]
    none = row_targets([[4, -3], [4, 3], [5, 3], [5, -3]], cam, transform, pixels['waypoint_rows_px'])
    assert none == [None] * 3


def test_real_pixel_annotation_needs_no_metric_calibration(tmp_path, pixels, spec):
    picture = tmp_path / 'frame.png'
    Image.new('RGB', (224, 224)).save(picture)
    manifest = tmp_path / 'data.jsonl'
    row = base_row(picture, manifest, 'frame', 'session', 'real', pixels, 'fixed-camera')
    row['calibration_status'] = 'unmeasured'
    save_manifest(manifest, [row], pixels, {})
    annotation = tmp_path / 'annotation.json'
    entry = dict(id='frame', image_sha256=row['image_sha256'], collision=[None] * 3,
                 waypoint_visible=[True, False, True], waypoint_uv_px=[[100., 200.5], None, [120., 80.5]], road_visible=True)
    write_json(annotation, dict(contract_hash=digest(pixels), annotations=[entry]))
    result = tmp_path / 'labelled.jsonl'
    apply_annotations(manifest, annotation, result, pixels)
    assert validate(result, pixels)['counts']['waypoints'] == 2
    labelled = read_jsonl(result)[0]
    assert labelled['calibration_status'] == 'unmeasured'
    assert 'waypoints_m' not in labelled['labels']
    target = FrameDataset(result, pixels, 'train')[0][1]
    assert target['waypoints_px'].shape == (3, 2)
    with pytest.raises(ValueError, match='contract differs'):
        validate(result, spec)
    entry['waypoint_uv_px'][0][1] = 180
    write_json(annotation, dict(contract_hash=digest(pixels), annotations=[entry]))
    with pytest.raises(ValueError, match='fixed image row'):
        apply_annotations(manifest, annotation, tmp_path / 'bad.jsonl', pixels)


def outputs(pixels, x=112):
    return (np.tile([[[9., -9., -9.]]], (1, 3, 1)),
            np.array([[[x, v] for v in pixels['waypoint_rows_px']]]),
            np.full((1, 3), 9.), np.full((1, 1), 9.))


@pytest.mark.parametrize('x,action', [(75, 'left'), (112, 'straight'), (150, 'right')])
def test_pixel_steering_and_physical_drive_guard(pixels, x, action):
    out = outputs(pixels, x)
    selected = select_candidate(out, pixels)
    assert selected['action'] == action
    assert selected['near_lateral_px'] == x - 112 and 'near_lateral_m' not in selected
    assert choose(out, pixels, {}, .01)['reason'] == 'drive_calibration_required'
    out[0][0, :, :] = [-9, -9, 9]
    assert select_candidate(out, pixels)['action'] == 'stop'


def test_pixel_invalid_and_hidden_predictions(pixels):
    out = outputs(pixels)
    out[1][0, 0, 0] = 224
    assert select_candidate(out, pixels)['reason'] == 'implausible_pixel_waypoints'
    out[2][0, 0] = -9
    assert select_candidate(out, pixels)['action'] == 'straight'
    out[2][:] = -9
    assert select_candidate(out, pixels)['action'] == 'stop'


def test_pixel_head_loss_units_and_checkpoint_rejection(tmp_path, pixels, spec):
    model = SharedModel(pixels)
    model.configure('road')
    out = model(torch.zeros(1, 3, 224, 224))
    np.testing.assert_allclose(out[1].detach()[0, :, 1], pixels['waypoint_rows_px'])
    target = dict(waypoints_px=torch.tensor([[[50., 200.5], [float('nan')] * 2, [float('nan')] * 2]]),
                  waypoint_valid=torch.tensor([[True, False, False]]), waypoint_visible_valid=torch.tensor([[True] * 3]),
                  waypoint_visible=torch.tensor([[1., 0., 0.]]), road_visible_valid=torch.tensor([[True]]), road_visible=torch.tensor([[1.]]))
    loss, _ = multitask_loss(out, target, pixels, 'road')
    loss.backward()
    assert torch.isfinite(loss) and all(p.grad is None for p in model.backbone.parameters())
    ckpt = tmp_path / 'pixel.pt'
    save_checkpoint(ckpt, model, pixels, 'road', trained_tasks=['road'])
    load_checkpoint(ckpt, pixels)
    with pytest.raises(ValueError, match='contract mismatch'):
        load_checkpoint(ckpt, spec)
    row = dict(labels=dict(waypoints_px=[[112., 200.5], None, None], waypoint_valid=[True, False, False],
                          waypoint_visible_valid=[True] * 3, waypoint_visible=[True, True, True],
                          collision_valid=[False] * 3, road_visible=True, road_visible_valid=True))
    a = metrics([row], outputs(pixels, 112), pixels)
    b = metrics([row], outputs(pixels, 117), pixels)
    assert b['waypoints']['mean_l2_px'] == 5 and 'mean_l2_m' not in b['waypoints']
    assert no_regression(b, a, 'road') and not no_regression(a, b, 'road')
    assert output_names(pixels)[1] == 'waypoints_px'


def test_pixel_export_runs_in_external_rgb_only_worker(tmp_path, pixels):
    import sys
    from jetank_ml.artifacts import export_onnx
    from jetank_ml.preprocess import preprocess
    sys.path.insert(0, str(ROOT.parent / 'virtual_track'))
    from model_bridge import ModelBridge
    from sim_core import choose_sim
    from geometry import load_config
    model = SharedModel(pixels).eval()
    # A diagnostic fixture exercises left/right/straight independently of a
    # learned collision head. It is never described as training performance.
    with torch.no_grad():
        model.collision_head.layers[-1].weight.zero_()
        model.collision_head.layers[-1].bias.copy_(torch.tensor([9., -9., -9.] * 3))
        model.road_head.layers[-1].weight.zero_()
        model.road_head.layers[-1].bias.copy_(torch.tensor([0., 0., 0., 9., 9., 9., 9.]))
    checkpoint, onnx = tmp_path / 'fixture.pt', tmp_path / 'fixture.onnx'
    save_checkpoint(checkpoint, model, pixels, 'merged', trained_tasks=[], diagnostic_fixture=True,
                    deployment_ready=False, smoke_limited=True)
    assert export_onnx(checkpoint, onnx, pixels)['passed']
    rgb = np.zeros((224, 224, 3), dtype=np.uint8)
    bridge = ModelBridge(onnx, sys.executable)
    try:
        ready = bridge.wait()
        assert ready['contract']['coordinate_version'] == pixels['coordinate_version']
        bridge.submit(rgb)
        result = tuple(np.asarray(x) for x in bridge.wait()['outputs'])
        with torch.inference_mode():
            expected = model(torch.from_numpy(preprocess(rgb, pixels)))
        for a, b in zip(expected, result):
            np.testing.assert_allclose(a.numpy(), b, atol=.001)
        command = choose_sim(result, pixels, load_config()['drive'])
        assert command['action'] == 'straight' and command['speed_mps'] > 0
    finally:
        bridge.close()
