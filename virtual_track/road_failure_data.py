# SPDX-License-Identifier: GPL-3.0-or-later
"""Measure recorded road errors and render new v6 views near difficult poses."""
import argparse
from collections import Counter
from functools import partial
import json
import math
from pathlib import Path
import random
import sys

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "virtual_track"), str(ROOT / "mobilenetv2_tools")]

from collect import run_collection
from geometry import initial_pose_clear, load_config, nearest_path, wrap
from jetank_ml.camera import world_camera
from jetank_ml.common import read_json, read_jsonl, write_json
from jetank_ml.pixel_targets import pixel_route_labels
from renderer import actual_pose_and_obstacles, build_scene, camera_model, make_bvh, visibility_and_depth


def move_camera(scene, pose):
    rig = scene.objects["Jetank_Rig"]
    rig.location.x, rig.location.y = pose["x"], pose["y"]
    rig.rotation_euler.z = pose["yaw"]
    bpy.context.view_layer.update()


def observe(scene, frame, config, spec):
    model = camera_model(config, frame)
    tree, materials = make_bvh(scene)
    semantic, depth = visibility_and_depth(scene.camera, model, tree, materials)
    transform = world_camera({"world_from_camera_blender": [list(row) for row in scene.camera.matrix_world]})
    points, visible, reasons = pixel_route_labels(frame["layout"]["points"], model, transform, depth, semantic, spec)
    return points, visible, reasons, int(np.count_nonzero(semantic == 1))


def diagnose(episodes, output, spec):
    reports = {}
    thresholds = spec["thresholds"]
    sigmoid = lambda n: 1 / (1 + math.exp(-n))
    for case in ("on_track", "left_departure", "right_departure", "heading_error", "reverse", "lost"):
        directory = episodes[case]
        trajectory = read_jsonl(directory / "trajectory.jsonl")
        frame = read_json(directory / "scene.json")["frame"]
        config = read_json(directory / "config.json")
        scene = build_scene(frame, config)
        # Inspect all moving frames and each distinct stopped camera pose once.
        seen, records = {}, []
        for step in trajectory:
            pose = step["pose_before"]
            key = tuple(round(pose[k], 5) for k in ("x", "y", "yaw"))
            if key not in seen:
                move_camera(scene, pose)
                seen[key] = observe(scene, frame, config, spec)
            points, visible, reasons, road_pixels = seen[key]
            _, predicted, logits, road = step["outputs"]
            vp = [sigmoid(n) for n in logits[0]]
            rp = sigmoid(road[0][0])
            records.append({"step": step["step"], "image": step["image"], "reason": step["command"]["reason"],
                            "road_probability": rp, "prediction_visible": [v >= thresholds["waypoint_visible_min"] for v in vp],
                            "truth_visible": visible, "truth_visibility_reasons": reasons, "track_mask_pixels": road_pixels,
                            "pixel_errors": [abs(pt[0] - pred[0]) if pt is not None else None for pt,pred in zip(points,predicted[0])],
                            "road_below_threshold_with_visible_waypoint": rp < thresholds["road_visible_min"] and any(visible)})
        reports[case] = {"reasons": dict(Counter(row["reason"] for row in records)), "frames": records}
        print("DIAGNOSED", case, len(records), flush=True)
    write_json(output, reports)


class Sampler:
    def __init__(self, variants, episodes, spec):
        self.variants = variants
        self.spec = spec
        self.active_layout = None
        self.scene = None
        trajectories = {name: read_jsonl(path / "trajectory.jsonl") for name,path in episodes.items()}
        self.anchors = [[trajectories[v["episode"]][step]["pose_before"] for step in v["steps"]] for v in variants]

    def sample(self, config, layout, variant_index, seed):
        variant = self.variants[int(variant_index)]
        camera, points = layout["camera"], layout["points"]
        rng = random.Random(seed)
        for i in range(1, 161):
            anchor = rng.choice(self.anchors[int(variant_index)])
            angle = rng.uniform(-math.pi, math.pi)
            distance = rng.uniform(0.018, 0.075)
            pose = {"x": anchor["x"] + distance * math.cos(angle), "y": anchor["y"] + distance * math.sin(angle),
                    "yaw": wrap(anchor["yaw"] + rng.uniform(-0.48, 0.48))}
            if variant.get("off_track") and nearest_path(points, [pose["x"], pose["y"]])[0] < config["track"]["off_track_threshold_m"]:
                continue
            frame = {"seed": (seed + i * 104729) % 2147483647, "initial_frame_seed": seed, "sampling_attempts": i,
                     "layout": layout, "pose": pose, "objects": [], "scenario": variant["case"]}
            if self.active_layout != layout["layout_seed"]:
                self.scene = build_scene(frame, config)
                self.active_layout = layout["layout_seed"]
            else:
                move_camera(self.scene, pose)
            actual, obstacles = actual_pose_and_obstacles(self.scene)
            if not initial_pose_clear(actual, obstacles, config, camera):
                continue
            _, visible, _, _ = observe(self.scene, frame, config, self.spec)
            count = sum(visible)
            mode = variant["visibility"]
            if ((mode == "some" and count) or (mode == "partial" and 0 < count < len(visible)) or (mode == "none" and not count)):
                return frame
        raise RuntimeError(f"Could not sample {variant} with seed {seed}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("diagnose", "capture"))
    parser.add_argument("--simulation", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--first-group", type=int, default=0)
    parser.add_argument("--groups", type=int)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    episodes = {result["scenario"]: args.simulation / result["directory"]
                for result in read_json(args.simulation / "summary.json")["results"]}
    spec = read_json(ROOT / "mobilenetv2_tools/configs/contract_motion_v6.json")
    if args.action == "diagnose":
        diagnose(episodes, args.output, spec)
        return
    plan = read_json(args.plan)
    variants = plan["variants"]
    config = load_config()
    config["render"]["engine"] = "BLENDER_EEVEE"
    config["track"]["routes"] = [spec["route_id"]]
    config["scenarios"] = [str(i) for i in range(len(variants))]
    config["split_cycle"] = ["train"]
    config["randomization"].update(obstacle_count=[0, 0], camera_height_jitter_m=.004,
                                   camera_pitch_jitter_deg=2.0, illumination_gain_range=[.9, 1.1])
    config["labels"]["collision_label_source"] = spec["collision_label_source"]
    config["labels"]["canonical_road"] = {key: spec[key] for key in ("coordinate_version", "waypoint_rows_px")}
    groups = args.groups if args.groups is not None else plan["sessions"] - args.first_group
    if not 0 <= args.first_group < args.first_group + groups <= plan["sessions"]:
        parser.error("Group range must fit the plan")
    sampler = Sampler(variants, episodes, spec)
    run_collection(config, args.output, count=groups * len(variants), seed=plan["seed"], legacy=False,
                   first_group=args.first_group, frame_sampler=sampler.sample)


if __name__ == "__main__":
    main()
