# SPDX-License-Identifier: GPL-3.0-or-later
"""Capture visible v6 road targets under alternate surface and light presets."""
import argparse
import math
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "virtual_track"), str(ROOT / "mobilenetv2_tools")]

from collect import run_collection
from collect_road import pose_candidate
from geometry import initial_pose_clear, load_config, nearest_path, wrap
from jetank_ml.common import read_json, read_jsonl, write_json
from renderer import actual_pose_and_obstacles, build_scene
from road_failure_data import move_camera, observe


def profile_config(plan, profile, spec):
    config = load_config()
    environment = {"name": profile["name"]}
    if profile.get("lighting"):
        environment.update(lighting=plan["lighting"][profile["lighting"]],
                           floor=plan["floors"].get(profile["floor"]), mat_tint=profile["mat_tint"],
                           mat_roughness=profile["mat_roughness"])
    config["appearance"]["environment"] = environment
    config["render"]["engine"] = "BLENDER_EEVEE"
    config["track"]["routes"] = [spec["route_id"]]
    if profile.get("random_cycle"):
        config["track"]["type"] = "random_cycle"
        config["randomization"]["line_width_range_m"] = [.026, .038]
    config["labels"]["collision_label_source"] = spec["collision_label_source"]
    config["labels"]["canonical_road"] = {key: spec[key] for key in ("coordinate_version", "waypoint_rows_px")}
    config["randomization"].update(obstacle_count=[0, 0], illumination_gain_range=[0.92, 1.08])
    scenarios = ("failure_scenarios" if "anchor_trajectory" in profile else
                 "cycle_training_scenarios" if profile.get("random_cycle") and profile["split"] == "train" else
                 "scenarios")
    config["scenarios"] = profile.get("scenarios", plan.get(scenarios, plan["scenarios"]))
    config["split_cycle"] = [profile["split"]]
    return config


def failure_anchors(path):
    rows = read_jsonl(path)
    if len(rows) < 10 or rows[-1]["termination"] not in ("stalled", "no_route_progress", "time_limit"):
        raise ValueError(f"Expected a failed drive trajectory in {path}")
    last_progress = max((i for i in range(1, len(rows))
                         if rows[i]["route_coverage_fraction"] > rows[i-1]["route_coverage_fraction"]), default=0)
    windows = {"failure_approach": (last_progress - 38, last_progress - 12),
               "failure_turn": (last_progress - 12, last_progress + 13),
               "failure_exit": (last_progress + 13, len(rows)),
               "failure_recovery": (last_progress - 14, len(rows))}
    return {case: [row["pose_before"] for row in rows[max(0, start):min(len(rows), end)]]
                  or [rows[-1]["pose_before"]] for case, (start, end) in windows.items()}


def near_failure(anchors, case, rng):
    pose = rng.choice(anchors[case])
    lateral_limit = .11 if case == "failure_recovery" else .05
    yaw_limit = .68 if case == "failure_recovery" else .35
    along = rng.uniform(-.075, .075)
    lateral = rng.uniform(-lateral_limit, lateral_limit)
    c, s = math.cos(pose["yaw"]), math.sin(pose["yaw"])
    return {"x": pose["x"] + along*c - lateral*s, "y": pose["y"] + along*s + lateral*c,
            "yaw": wrap(pose["yaw"] + rng.uniform(-yaw_limit, yaw_limit))}


class Sampler:
    def __init__(self, spec, anchors=None):
        self.spec = spec
        self.anchors = anchors or {}
        self.active_layout = None
        self.scene = None

    def sample(self, config, layout, case, seed):
        rng = random.Random(seed)
        reverse = case.endswith("_reverse") or (case.startswith("recover_") and layout["layout_seed"] % 2 == 0)
        for attempt in range(1, 161):
            curve_min = 14 if config["track"].get("type") == "random_cycle" else 28
            edge = case.startswith("edge_")
            if case in self.anchors:
                pose = near_failure(self.anchors, case, rng)
            else:
                source = rng.choice(("heading_left", "heading_right")) if edge else case
                pose = pose_candidate(layout["points"], layout["camera"], source, rng, reverse, curve_min_deg=curve_min)
            if pose is None:
                continue
            if case.startswith("recover_"):
                near = nearest_path(layout["points"], [pose["x"], pose["y"]])
                sign = (1 if case.endswith("_left") else -1) * (-1 if reverse else 1)
                if near[5] * sign <= config["track"]["off_track_threshold_m"]:
                    continue
            frame = {"seed": (seed + attempt * 104729) % 2147483647, "initial_frame_seed": seed,
                     "sampling_attempts": attempt, "scenario": case, "pose": pose,
                     "objects": [], "layout": layout}
            if self.active_layout != layout["layout_seed"]:
                self.scene = build_scene(frame, config)
                self.active_layout = layout["layout_seed"]
            else:
                move_camera(self.scene, pose)
            actual, objects = actual_pose_and_obstacles(self.scene)
            if not initial_pose_clear(actual, objects, config, layout["camera"]):
                continue
            _, visible, _, track_pixels = observe(self.scene, frame, config, self.spec)
            if case == "lost" and track_pixels == 0:
                return frame
            if case != "lost" and any(visible) and (not edge or not all(visible)):
                return frame
        raise RuntimeError(f"Could not sample {case} for seed {seed}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profiles", nargs="+", required=True)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    plan = read_json(args.plan)
    if "appearance_catalog" in plan:
        catalog = read_json(args.plan.with_name(plan["appearance_catalog"]))
        for key in ("lighting", "floors"):
            plan.setdefault(key, catalog[key])
    profiles = {profile["name"]: (index, profile) for index,profile in enumerate(plan["profiles"])}
    if len(set(args.profiles)) != len(args.profiles) or set(args.profiles) - profiles.keys():
        parser.error("Choose distinct profiles from the plan")
    args.output.mkdir(parents=True, exist_ok=True)
    spec = read_json(ROOT / "mobilenetv2_tools/configs/contract_motion_v6.json")
    for name in args.profiles:
        number, profile = profiles[name]
        config = profile_config(plan, profile, spec)
        seed = plan["seed"] + number * 7919
        anchors = failure_anchors(args.plan.parent / profile["anchor_trajectory"]) if "anchor_trajectory" in profile else None
        run_collection(config, args.output / name, count=profile["groups"] * len(config["scenarios"]),
                       seed=seed, legacy=False, frame_sampler=Sampler(spec, anchors).sample)
        write_json(args.output / name / "environment_profile.json", profile)


if __name__ == "__main__":
    main()
