"""Geometry and label checks only; no training or model construction."""
import copy

import numpy as np
import pytest

from jetank_ml.collision_audit import collision_diagnostics
from jetank_ml.common import ROOT, contract, read_jsonl, output_names
from jetank_ml.data import collision_label, convert_sim, simulator_module


@pytest.fixture
def visible_spec():
    return contract(ROOT / 'configs/contract_pixel_visible_v5.json')


def diagnose(spec, objects, cloud=None):
    camera = dict(width=224, world_from_camera_blender=[[1, 0, 0, .2], [0, 1, 0, 0], [0, 0, 1, .09], [0, 0, 0, 1]])
    return collision_diagnostics(dict(x=0., y=0., yaw=0.), objects, camera, spec, simulator_module(),
                                 cloud, None if cloud is None else np.full(len(cloud), 2))


def corridor(gap):
    return [dict(shape='box', x=.2, y=sign*(gap/2+.04), yaw=0., length=.8, width=.08, height=.2)
            for sign in (1, -1)]


@pytest.mark.parametrize('gap,expected', [(.202, 'clear'), (.198, 'blocked'), (.20004, 'unresolved')])
def test_tight_gap_is_physical_not_safety_margin_label(visible_spec, gap, expected):
    a = diagnose(visible_spec, corridor(gap))['candidates'][1]
    assert a['margin_contact'] is not None
    assert a['physical_sweep']['status'] == expected


def test_unseen_blocker_is_excluded_not_clear_or_unknown(visible_spec):
    obstacle = dict(shape='box', x=.27, y=0., length=.06, width=.1, height=.2)
    other = dict(shape='box', x=.27, y=1., length=.06, width=.1, height=.2)
    # Visible unrelated object must not justify the hidden object's blocked label.
    cloud = np.array([[.24, 1.+dy, .1] for dy in (-.02, 0., .02)])
    g = diagnose(visible_spec, [obstacle, other], cloud)
    a = g['candidates'][1]
    assert a['physical_sweep']['status'] == 'blocked'
    assert g['objects'][1]['visible_pixels'] == 3
    assert a['visible_cause_pixels'] == 0
    assert collision_label(True, 1., a['visible_cause_pixels'], visible_spec) is None
    cloud[:, 1] -= 1.
    a = diagnose(visible_spec, [obstacle, other], cloud)['candidates'][1]
    assert a['visible_cause_pixels'] == 3
    assert collision_label(True, 0., 3, visible_spec) == 1
    assert collision_label(False, 0., 0, visible_spec) == 0


def test_adaptive_sweep_finds_collision_between_coarse_samples(visible_spec):
    spec = copy.deepcopy(visible_spec)
    spec['robot'].update(length_m=.001, width_m=.001)
    obstacle = dict(shape='cylinder', x=.005, y=0., radius=.0002, height=.02)
    a = diagnose(spec, [obstacle])['candidates'][1]
    assert a['body_contact'] is None  # Old 1cm samples miss this object.
    assert a['physical_sweep']['status'] == 'blocked'


def test_model_input_output_and_actions_unchanged(visible_spec):
    old = contract(ROOT / 'configs/contract_pixel_v3.json')
    for key in ('input', 'heads', 'backbone', 'robot', 'paths', 'directions', 'states', 'waypoint_rows_px'):
        assert old[key] == visible_spec[key]
    assert output_names(old) == output_names(visible_spec)


def test_reported_frames_keep_pixels_and_have_explainable_labels(tmp_path, visible_spec):
    folder = ROOT / 'runs/auto_labels_20261116_01'
    if not (folder / 'frames_4ed30cb15493/labels.jsonl').is_file():
        pytest.skip('Local 24-frame fixture not installed')
    output = tmp_path / 'dataset.jsonl'
    result = convert_sim(folder / 'frames_4ed30cb15493', output, visible_spec)
    rows = read_jsonl(output)
    old = read_jsonl(folder / 'prepared_pixel_v3/dataset.jsonl')
    assert result['counts']['collision'] == {'clear': 49, 'blocked': 22}
    assert result['counts']['collision_excluded'] == 1
    for n, expected in {1: [0, 0, 0], 4: [None, 0, 0], 6: [0, 0, 0], 17: [1, 0, 0], 23: [1, 1, 0]}.items():
        assert rows[n-1]['labels']['collision'] == expected
    for a, b in zip(old, rows):
        assert a['image_sha256'] == b['image_sha256']
        for key in ('waypoints_px', 'waypoint_valid', 'waypoint_visible', 'road_visible'):
            assert a['labels'][key] == b['labels'][key]
        for value, valid, evidence in zip(b['labels']['collision'], b['labels']['collision_valid'], b['annotation_audit']['collision_geometry']['candidates']):
            if value == 1:
                assert valid and evidence['visible_cause_pixels'] >= 3 and evidence['physical_sweep']['status'] == 'blocked'
    assert rows[16]['annotation_audit']['collision_geometry']['objects'][26]['visible_bbox_px'] == [0, 79, 5, 104]
    from jetank_ml.learning import FrameDataset
    dataset = FrameDataset(output, visible_spec, rows[3]['split'])
    i = next(i for i, r in enumerate(dataset.rows) if r['id'] == rows[3]['id'])
    _, target, _ = dataset[i]
    assert target['collision_valid'].tolist() == [False, True, True]
