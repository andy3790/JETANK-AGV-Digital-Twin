import copy
import json

import pytest

from baseline_training.adaptation_data import load_synthetic, replay_weights


def fixture_data():
    rows = []
    for i, split in enumerate(("train", "val", "test")):
        for variant in ("clear", "blocked", "side_object"):
            rows.append(dict(split=split, group=split + "_0", layout_seed=i, frame_seed=i + 10,
                             sha256=split + variant, variant=variant, path="unused",
                             collision_target=int(variant != "blocked"), obstacle_visible=variant == "blocked",
                             side_object_visible=variant == "side_object",
                             road_target=[.2, -.02], road_visible=True))
    return {"status": "complete", "rows": rows}


def audit(tmp_path, data):
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return load_synthetic(path, verify=False)


def test_paired_groups_and_holdout_pass_audit(tmp_path):
    assert len(audit(tmp_path, fixture_data())["rows"]) == 9


@pytest.mark.parametrize("field", ["group", "sha256", "scene_seed"])
def test_rejects_scene_or_image_leakage(tmp_path, field):
    data = fixture_data()
    if field == "scene_seed":
        for key in ("layout_seed", "frame_seed"):
            data["rows"][3][key] = data["rows"][0][key]
    else:
        data["rows"][3][field] = data["rows"][0][field]
    with pytest.raises(ValueError, match="leaked"):
        audit(tmp_path, data)


@pytest.mark.parametrize("change", ["invisible", "off_camera_side", "wrong_class", "metric_point", "missing_pair"])
def test_rejects_ambiguous_or_incompatible_labels(tmp_path, change):
    data = fixture_data()
    if change == "invisible":
        data["rows"][1]["obstacle_visible"] = False
    elif change == "off_camera_side":
        data["rows"][2]["side_object_visible"] = False
    elif change == "wrong_class":
        data["rows"][1]["collision_target"] = 1
    elif change == "metric_point":
        data["rows"][0]["road_target"] = [.3, .2]
    else:
        data["rows"].pop()
    with pytest.raises(ValueError):
        audit(tmp_path, data)


def test_replay_weights_preserve_domains_and_classes():
    rows = ([dict(domain="real", target=0)] * 30 + [dict(domain="real", target=1)] * 30
            + [dict(domain="synthetic", target=0)] * 128 + [dict(domain="synthetic", target=1)] * 256)
    weights = replay_weights(rows, "collision")
    for domain in ("real", "synthetic"):
        for target in (0, 1):
            assert sum(w for r, w in zip(rows, weights) if r == dict(domain=domain, target=target)) == pytest.approx(.25)
    assert sum(weights) == pytest.approx(1.)
    changed = replay_weights(rows, "collision", .7)
    assert sum(w for r, w in zip(rows, changed) if r["domain"] == "real") == pytest.approx(.7)
    assert sum(changed) == pytest.approx(1.)
    with pytest.raises(ValueError):
        replay_weights(rows, "collision", 1.)


def test_comparison_groups_only_consecutive_equivalent_cases():
    from baseline_training.compare_driving import batches, ROOT
    plan = json.loads((ROOT / "baseline_training/adaptation_plan.json").read_text())
    groups = batches(plan["evaluation"]["cases"])
    assert [len(group) for group in groups] == [1, 3, 2]
    assert groups[0][0]["role"] == "development_regression"
    assert all(c["role"] == "heldout" for group in groups[1:] for c in group)


def test_ground_truth_scoring_distinguishes_required_and_false_stops(tmp_path):
    from baseline_training.compare_driving import score_episode, ROOT
    config = json.loads((ROOT / "virtual_track/config.json").read_text())
    scene = {"obstacles": [{"shape": "box", "x": .35, "y": 0., "length": .05, "width": .1}]}
    rows = [{"command": {"reason": "legacy_blocked"}, "pose_before": {"x": 0., "y": 0., "yaw": yaw}}
            for yaw in (0., 3.141592653589793)]
    for name, value in (("config.json", config), ("scene.json", scene)):
        (tmp_path / name).write_text(json.dumps(value))
    trajectory = "\n".join(json.dumps(row) for row in rows)
    (tmp_path / "trajectory.jsonl").write_text(trajectory)
    report = score_episode(tmp_path, {"collision": False})
    assert report["false_collision_stop_frames"] == 1
    assert report["valid_collision_stop_frames"] == 1
    assert report["hazard_stop_without_collision"]
    assert (tmp_path / "trajectory.jsonl").read_text() == trajectory
