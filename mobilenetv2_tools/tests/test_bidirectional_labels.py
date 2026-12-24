import math

import numpy as np
import pytest
from PIL import Image

from jetank_ml.common import ROOT, contract, digest
from jetank_ml.data import base_row, route_waypoints, save_manifest, validate
from jetank_ml.notebook import resolve_contract
from jetank_ml.paths import world_to_body
from jetank_ml.workflow import collection_plan


def bidirectional():
    return contract(ROOT / 'configs/contract_bidirectional_v2.json')


@pytest.mark.parametrize('pose', [dict(x=0, y=.03, yaw=0), dict(x=0, y=.03, yaw=math.pi),
                                 dict(x=-1, y=0, yaw=0), dict(x=-1, y=.5, yaw=-math.pi/2)])
def test_route_storage_order_does_not_set_driving_direction(pose):
    spec = bidirectional()
    path = [[-1, 0], [1, 0], [1, 2], [-1, 2]]
    forward, sign, _ = route_waypoints(path, pose, spec)
    reversed_storage, reverse_sign, _ = route_waypoints(list(reversed(path)), pose, spec)
    assert forward is not None and sign == -reverse_sign
    np.testing.assert_allclose(forward, reversed_storage, atol=1e-9)
    assert np.all(world_to_body(forward, pose)[:, 0] > 0)


def test_perpendicular_heading_is_unannotated_not_forced_to_storage_direction():
    points, sign, _ = route_waypoints([[-1, 0], [1, 0], [1, 2], [-1, 2]],
                                     dict(x=0, y=0, yaw=math.pi/2), bidirectional())
    assert points is None and sign == 0


def test_legacy_direction_and_model_tensor_contract_are_preserved(spec):
    new = bidirectional()
    for key in ('input', 'preprocess_version', 'backbone', 'heads', 'directions', 'states', 'waypoint_distances_m'):
        assert new[key] == spec[key]
    assert new['path_version'] != spec['path_version'] and digest(new) != digest(spec)
    pose = dict(x=0, y=0, yaw=math.pi)
    path = [[-1, 0], [1, 0], [1, 2], [-1, 2]]
    old, sign, _ = route_waypoints(path, pose, spec)
    assert sign == 1 and np.all(world_to_body(old, pose)[:, 0] < 0)


def test_notebook_follows_dataset_contract_and_rejects_mixed_versions(tmp_path, spec):
    new = bidirectional()
    picture = tmp_path / 'image.png'
    Image.new('RGB', (224, 224)).save(picture)
    manifest = tmp_path / 'data.jsonl'
    row = base_row(picture, manifest, 'frame', 'session', 'synthetic', new, 'camera')
    save_manifest(manifest, [row], new, {})
    assert resolve_contract(manifest) == new
    validate(manifest, new)
    with pytest.raises(ValueError, match='contract differs'):
        validate(manifest, spec)


def test_collector_snapshot_uses_same_direction_rule_as_converter():
    spec = bidirectional()
    configured, _ = collection_plan(ROOT / 'workflows/collect_pilot.json', spec)
    assert configured['labels']['waypoint_direction'] == spec['waypoint_direction']
    assert configured['labels']['near_lookahead_m'] == spec['waypoint_distances_m'][0]
