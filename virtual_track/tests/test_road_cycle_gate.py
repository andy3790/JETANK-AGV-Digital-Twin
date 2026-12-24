from pathlib import Path
import random
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "virtual_track"), str(ROOT / "team_tools")]

from geometry import load_config, random_cycle, sample_layout
from sim_core import pursuit_yaw
from jetank_ml.camera import pixels_to_ground, project
from path_tracking import PathTracker
from road_cycle_gate import classify, followup_plan, lap_pass, read


def test_random_cycle_is_seeded_and_uses_shared_outer_route():
    config = load_config()
    config["track"].update(type="random_cycle", routes=["outer"])
    a = sample_layout(config, 11)
    b = sample_layout(config, 12)
    assert a == sample_layout(config, 11)
    assert a["points"] != b["points"]
    assert a["route_id"] == "outer" and a["reference_map"] is None
    assert len(set(map(tuple, random_cycle(config, random.Random(11))))) == config["track"]["samples"]


def test_gate_requires_visible_start_and_a_completed_lap_and_triggers_at_13_px():
    plan = read(ROOT / "team_tools/plans/road_cycle_20261117.json")
    clear = {"start_visible_waypoints": 1, "laps_completed": 1, "termination": "lap_complete",
             "collision": False, "route_coverage_fraction": 1., "mean_cross_track_error_m": .04}
    assert lap_pass(clear)
    assert not lap_pass(dict(clear, start_visible_waypoints=0))
    assert not lap_pass(dict(clear, laps_completed=0, termination="time_limit"))
    assert not lap_pass(dict(clear, collision=True))

    def metrics(px):
        return {"waypoints": {"mean_l2_px": px, "p95_l2_px": 20},
                "waypoint_visibility": {"count": 78, "error_rate": 0}, "road_visibility": {"error_rate": 0}}

    trials = {case["id"]: {"before": clear, "after": clear} for case in plan["evaluation"]}
    scores = {case["test_group"]: {"before": metrics(12), "after": metrics(12.9)} for case in plan["evaluation"]}
    scores["cool_wood"]["after"] = metrics(13)
    trials["random_tile"]["after"] = dict(clear, laps_completed=0, termination="time_limit")
    review = classify(plan, scores, trials)
    assert review["reference_protected"]
    assert review["next_collection"] == ["wood", "random_tile"]


def test_ground_pursuit_turns_toward_the_visible_side():
    camera = {"fx": 115, "fy": 135, "cx": 112, "cy": 112, "distortion": [0, 0, 0, 0],
              "body_from_camera_opencv": [[0, 0, 1, .20], [-1, 0, 0, 0], [0, -1, 0, .09], [0, 0, 0, 1]]}
    assert pursuit_yaw([[90, 180]], [1], camera, .08) > 0
    assert pursuit_yaw([[112, 180]], [1], camera, .08) == 0
    assert pursuit_yaw([[134, 180]], [1], camera, .08) < 0


def test_visual_trace_finds_the_tape_and_transports_it_with_ego_motion():
    camera = {"width": 224, "height": 224, "fx": 115, "fy": 135, "cx": 112, "cy": 112,
              "distortion": [0, 0, 0, 0], "body_from_camera_opencv": [
                  [0, 0, 1, .20], [-1, 0, 0, 0], [0, -1, 0, .09], [0, 0, 0, 1]]}
    u, v = np.meshgrid(np.arange(224) + .5, np.arange(130, 224) + .5)
    ground = pixels_to_ground(np.column_stack((u.ravel(), v.ravel())), camera)
    rgb = np.full((224, 224, 3), 165, dtype=np.uint8)
    on_tape = (np.abs(ground[:, 1]-.055) < .009).reshape(v.shape)
    rgb[130:][on_tape] = 29
    tracker = PathTracker(camera)
    approx = [[.28, .027, .003], [.35, .028, .003]]
    pixels, _, _ = project(approx, camera, camera["body_from_camera_opencv"])
    assert tracker.steering(rgb, pixels, [.7, .3], .08) > 0
    assert len(tracker.trace) >= 4
    assert abs(np.median(tracker.trace[:, 1])-.055) < .008
    previous = tracker.trace.copy()
    tracker.advance([.08, 0], [.08, 0], .1)
    np.testing.assert_allclose(tracker.trace[:, :2], previous[:, :2]-[.008, 0])
    np.testing.assert_allclose(tracker.trace[:, 2], .1)


def test_followup_preserves_failed_appearances_and_uses_training_only():
    plans = ROOT / "team_tools/plans"
    plan = read(plans / "road_cycle_20261117.json")
    catalog = read(plans / plan["appearance_catalog"])
    plan.update({key: catalog[key] for key in ("lighting", "floors")})
    fresh = followup_plan(plan, {"next_collection": ["reference", "random_tile"]}, seed=45017)
    reference, tile = fresh["profiles"]
    assert fresh["seed"] == 45017
    assert reference == {"name": "followup_reference", "split": "train", "groups": 3}
    assert tile["floor"] == "tile" and tile["random_cycle"] and tile["split"] == "train"
