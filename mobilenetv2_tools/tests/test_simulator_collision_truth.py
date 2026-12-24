"""Label/data checks only: no model construction, optimization or training."""
import copy

import numpy as np
import pytest

from jetank_ml.common import ROOT, OUTPUT_SHAPES, contract, output_names, read_json, read_jsonl, write_json
from jetank_ml.data import collision_label, convert_sim, require_collision_classes, save_manifest, simulator_module, validate
from jetank_ml.paths import samples, sweep_margin
from jetank_ml.workflow import collection_plan, readiness


@pytest.fixture
def truth_spec():
    return contract(ROOT / 'configs/contract_pixel_truth_v4.json')


@pytest.mark.parametrize('coverage,hits', [(0., 0), (.5, 0), (.99, 0), (1., 100)])
def test_scene_truth_does_not_depend_on_visibility(truth_spec, spec, coverage, hits):
    assert collision_label(False, coverage, hits, truth_spec) == 0
    assert collision_label(True, coverage, hits, truth_spec) == 1
    if coverage < .98:
        assert collision_label(False, coverage, hits, spec) == 2
    if hits == 0:
        assert collision_label(True, coverage, hits, spec) == 2


def test_empty_scene_supplies_three_clear_targets(truth_spec):
    geometry = simulator_module()
    for direction in range(3):
        blocked = any(geometry.collides(dict(x=x, y=y, yaw=yaw), [], truth_spec['robot'], sweep_margin(truth_spec, direction))
                      for x, y, yaw in samples(truth_spec, direction))
        assert collision_label(blocked, 0., 0, truth_spec) == 0


def test_binary_truth_has_no_fabricated_unknown_class_requirement(truth_spec, spec):
    rows = [dict(labels=dict(collision=[0, 1, 0], collision_valid=[True] * 3))]
    require_collision_classes(rows, truth_spec, 'train')
    with pytest.raises(ValueError, match='clear/blocked/unknown'):
        require_collision_classes(rows, spec, 'train')
    rows[0]['labels']['collision'] = [0] * 3
    with pytest.raises(ValueError, match='clear/blocked'):
        require_collision_classes(rows, truth_spec, 'train')


def test_truth_collection_is_not_blocked_by_legacy_visibility_gate(tmp_path, truth_spec, spec):
    plan = read_json(ROOT / 'workflows/collect_pilot.json')
    plan['purpose'] = 'training'
    path = tmp_path / 'plan.json'
    write_json(path, plan)
    _, old = collection_plan(path, spec)
    config, new = collection_plan(path, truth_spec)
    assert not old['collection_allowed'] and new['collection_allowed']
    assert new['camera_coverage']['diagnostic_only']
    assert new['camera_coverage']['nominal_no_occlusion_upper_bound'] == old['camera_coverage']['nominal_no_occlusion_upper_bound']
    assert config['labels']['collision_label_source'] == truth_spec['collision_label_source']


def test_model_input_and_output_contract_stay_identical(truth_spec):
    old = contract(ROOT / 'configs/contract_pixel_v3.json')
    for key in ('input', 'preprocess_version', 'backbone', 'heads', 'states', 'directions', 'paths', 'robot', 'waypoint_rows_px', 'coordinate_version'):
        assert old[key] == truth_spec[key]
    assert output_names(old) == output_names(truth_spec)
    assert OUTPUT_SHAPES == ((1, 3, 3), (1, 3, 2), (1, 3), (1, 1))


def test_existing_pilot_relabels_only_collision_and_keeps_rgb_only_input(tmp_path, truth_spec):
    folder = ROOT / 'runs/auto_labels_20261116_01'
    if not (folder / 'frames_4ed30cb15493/labels.jsonl').is_file():
        pytest.skip('Existing 24-frame integration fixture is not installed')
    old = read_jsonl(folder / 'prepared_pixel_v3/dataset.jsonl')
    manifest = tmp_path / 'data.jsonl'
    convert_sim(folder / 'frames_4ed30cb15493', manifest, truth_spec)
    new = read_jsonl(manifest)
    counts = [0, 0, 0]
    for a, b in zip(old, new):
        assert a['image_sha256'] == b['image_sha256']
        expected = [int(v) for v in a['annotation_audit']['omniscient_blocked_for_audit_only']]
        assert b['labels']['collision'] == expected
        assert b['annotation_audit']['swept_collision_truth'] == [bool(v) for v in expected]
        for key in ('waypoints_px', 'waypoint_valid', 'waypoint_visible', 'road_visible'):
            assert a['labels'][key] == b['labels'][key]
        for value in expected:
            counts[value] += 1
    assert counts == [43, 29, 0]
    # The dataset loader only supplies image tensors as input. Changing scene
    # audit information must not change either the input or supervised targets.
    from jetank_ml.learning import FrameDataset
    before = FrameDataset(manifest, truth_spec, 'train')[0]
    modified = copy.deepcopy(new)
    for row in modified:
        row['annotation_audit'] = dict(pose=[999, 999], ground_coverage=[1, 1, 1], swept_collision_truth=[True] * 3)
    altered = tmp_path / 'altered.jsonl'
    save_manifest(altered, modified, truth_spec, {})
    after = FrameDataset(altered, truth_spec, 'train')[0]
    np.testing.assert_array_equal(before[0], after[0])
    for key in before[1]:
        np.testing.assert_array_equal(before[1][key], after[1][key])
    modified[0]['labels']['collision'][0] = 2
    invalid = tmp_path / 'invalid.jsonl'
    save_manifest(invalid, modified, truth_spec, {})
    with pytest.raises(ValueError, match='clear/blocked truth'):
        validate(invalid, truth_spec)


def test_prepared_truth_pilot_passes_label_readiness(truth_spec):
    manifest = ROOT / 'runs/auto_labels_20261116_01/prepared_truth_v4/dataset.jsonl'
    if not manifest.is_file():
        pytest.skip('Prepared pilot is not installed')
    report = readiness(manifest, truth_spec)
    assert report['training_allowed'] and not report['blockers']
    assert report['required_collision_states'] == ['clear', 'blocked']
    assert all(s['collision']['unknown'] == 0 for s in report['splits'].values())
