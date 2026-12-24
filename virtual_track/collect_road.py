# SPDX-License-Identifier: GPL-3.0-or-later
"""Place props and sample camera poses on the shared v6 road route in Blender."""
import argparse
import json
import math
from pathlib import Path
import random
import sys

import bpy
from mathutils import Vector
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "virtual_track"), str(ROOT / "mobilenetv2_tools")]

from collect import run_collection
from geometry import advance_path, initial_pose_clear, load_config, nearest_path, tangent, wrap
from jetank_ml.camera import project, rays, world_camera
from jetank_ml.pixel_targets import pixel_route_labels, row_targets
from renderer import actual_pose_and_obstacles, build_scene, camera_model, make_bvh, visibility_and_depth

PALETTE = [(0.68, 0.16, 0.06), (0.06, 0.36, 0.30), (0.07, 0.15, 0.60),
           (0.64, 0.55, 0.40), (0.035, 0.036, 0.04), (0.48, 0.10, 0.28)]
OCCLUSIONS = {"occlude_near": 0, "occlude_mid": 1, "occlude_far": 2}


def direction(a, b):
    return math.atan2(b[1] - a[1], b[0] - a[0])


def pose_candidate(points, camera, case, rng, reverse, *, curve_min_deg=28):
    route = points[::-1] if reverse and case != "lost" else points
    index = rng.randrange(len(route))
    start = route[index]
    middle = advance_path(route, index, 0.0, camera["forward_offset_m"])
    ahead = advance_path(route, index, 0.0, camera["forward_offset_m"] + 0.16)
    heading = direction(start, middle)
    bend = abs(wrap(direction(middle, ahead) - heading))
    if (case.startswith("straight_") and bend > math.radians(20)
            or case.startswith("curve_") and bend < math.radians(curve_min_deg)):
        return None

    lateral = rng.uniform(-0.060, 0.060)
    yaw = heading + rng.uniform(-0.15, 0.15)
    side = 1 if case.endswith("_left") else -1
    if case.startswith("recover_"):
        lateral = side * rng.uniform(0.108, 0.160)
        yaw = heading - side * rng.uniform(0.40, 0.83)
    elif case.startswith("heading_"):
        lateral = -side * rng.uniform(0.015, 0.085)
        yaw = heading + side * rng.uniform(0.33, 0.80)
    elif case == "lost":
        heading = tangent(route, index)
        lateral = -rng.uniform(0.44, 0.83)
        yaw = heading - math.pi / 2 + rng.uniform(-0.32, 0.32)
    return {"x": start[0] - lateral * math.sin(heading),
            "y": start[1] + lateral * math.cos(heading), "yaw": wrap(yaw)}


def camera_transform(pose, camera):
    yaw, pitch = pose["yaw"], math.radians(camera["pitch_down_deg"])
    c, s = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    x = pose["x"] + c * camera["forward_offset_m"] - s * camera["lateral_offset_m"]
    y = pose["y"] + s * camera["forward_offset_m"] + c * camera["lateral_offset_m"]
    return np.array([[s, -c * sp, c * cp, x], [-c, -s * sp, s * cp, y],
                     [0, -cp, -sp, camera["height_m"]], [0, 0, 0, 1]])


def prop(name, shape, x, y, rng, *, width, length, height, radius, collidable=True):
    return {"name": "obstacle_" + name, "shape": shape, "x": float(x), "y": float(y),
            "width": width, "length": length, "height": height, "radius": radius,
            "yaw": rng.uniform(-math.pi, math.pi), "collidable": collidable,
            "color": rng.choice(PALETTE) if collidable else PALETTE[4]}


def place_props(case, rng, pose, origin, point):
    if case in OCCLUSIONS:
        x, y, z = origin + rng.uniform(0.80, 0.98) * (point - origin)
        shape = rng.choice(("box", "cylinder", "board"))
        return [prop("occluder", shape, x, y, rng, length=rng.uniform(0.022, 0.062),
                     width=0.012 if shape == "board" else rng.uniform(0.022, 0.050),
                     height=float(z) + rng.uniform(0.008, 0.028), radius=rng.uniform(0.013, 0.027))]
    if case != "roadside_decoy":
        return []

    c, s = math.cos(pose["yaw"]), math.sin(pose["yaw"])
    side = rng.choice((-1, 1))
    objects = []
    for i in range(rng.randint(1, 3)):
        forward = rng.uniform(0.10, 0.32)
        lateral = side * rng.uniform(0.09, 0.20)
        radius = rng.uniform(0.027, 0.055)
        shape = rng.choice(("cylinder", "sphere", "box", "board"))
        objects.append(prop(f"side_{i}", shape, origin[0] + c * forward - s * lateral,
                            origin[1] + s * forward + c * lateral, rng, radius=radius,
                            length=rng.uniform(0.065, 0.125), width=0.014 if shape == "board" else 0.065,
                            height=2 * radius if shape == "sphere" else rng.uniform(0.055, 0.17)))
        side *= -1
    objects.append(prop("black_decoy", "board", origin[0] + 0.12 * c - side * 0.062 * s,
                        origin[1] + 0.12 * s + side * 0.062 * c, rng, radius=0.03,
                        length=rng.uniform(0.045, 0.115), width=rng.uniform(0.020, 0.042),
                        height=0.002, collidable=False))
    return objects


def object_at_pixel(scene, point, model, transform):
    uv, _, _ = project([point], model, transform)
    ray = rays(np.floor(uv) + 0.5, model)[0] @ transform[:3, :3].T
    hit, _, _, _, obj, _ = scene.ray_cast(bpy.context.evaluated_depsgraph_get(),
                                         Vector(transform[:3, 3]), Vector(ray))
    return obj.name if hit else None


def make_frame(config, layout, case, seed, spec):
    reverse = case.endswith("_reverse") or (
        not case.startswith(("straight_", "curve_")) and layout["layout_seed"] % 2 == 0)
    rows = spec["waypoint_rows_px"]
    model = camera_model(config, {"layout": layout})
    slot = OCCLUSIONS.get(case)
    for attempt in range(160):
        candidate = (seed + attempt * 104729) % 2147483647
        rng = random.Random(candidate)
        pose = pose_candidate(layout["points"], layout["camera"], case, rng, reverse)
        if pose is None:
            continue
        if case.startswith("recover_"):
            nearest = nearest_path(layout["points"], [pose["x"], pose["y"]])
            side = 1 if case == "recover_left" else -1
            if nearest[5] * side * (-1 if reverse else 1) <= config["track"]["off_track_threshold_m"]:
                continue
        transform = camera_transform(pose, layout["camera"])
        points = row_targets(layout["points"], model, transform, rows)
        if case == "lost":
            if any(p is not None for p in points):
                continue
        elif slot is not None:
            if points[slot] is None or sum(p is not None for p in points) < 2:
                continue
            uv, _, _ = project([points[slot]], model, transform)
            if not 10 <= uv[0, 0] <= 214:
                continue
        elif points[0] is None or sum(p is not None for p in points) < 2:
            continue

        objects = place_props(case, rng, pose, transform[:3, 3], points[slot] if slot is not None else None)
        frame = {"seed": candidate, "initial_frame_seed": seed, "sampling_attempts": attempt + 1,
                 "scenario": case, "pose": pose, "objects": objects, "layout": layout}
        scene = build_scene(frame, config)
        actual, obstacles = actual_pose_and_obstacles(scene)
        if not initial_pose_clear(actual, obstacles, config, layout["camera"]):
            continue
        bvh, classes = make_bvh(scene)
        semantic, depth = visibility_and_depth(scene.camera, model, bvh, classes)
        transform = world_camera({"world_from_camera_blender": [list(r) for r in scene.camera.matrix_world]})
        _, visible, reasons = pixel_route_labels(layout["points"], model, transform, depth, semantic, spec)
        if case == "lost" and not any(visible):
            return frame
        if (slot is not None and reasons[slot] == "occluded" and any(visible)
                and object_at_pixel(scene, points[slot], model, transform) == "obstacle_occluder"):
            return frame
        if case != "lost" and slot is None and visible[0] and sum(visible) >= 2:
            return frame
    raise RuntimeError(f"No valid {case} pose after 160 samples for seed {seed}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--groups", type=int)
    parser.add_argument("--first-group", type=int, default=0)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    spec = json.loads((ROOT / "mobilenetv2_tools/configs/contract_motion_v6.json").read_text(encoding="utf-8"))
    config = load_config()
    config["track"]["routes"] = [spec["route_id"]]
    config["scenarios"] = plan["scenarios"]
    config["split_cycle"] = ["train", "val", "test"]
    config["randomization"].update({key: plan[key] for key in (
        "camera_height_jitter_m", "camera_pitch_jitter_deg", "illumination_gain_range")})
    config["render"]["samples"] = plan["cycles_samples"]
    config["render"]["cycles_device_override"] = "OPTIX"
    config["labels"]["collision_label_source"] = spec["collision_label_source"]
    config["labels"]["canonical_road"] = {key: spec[key] for key in ("coordinate_version", "waypoint_rows_px")}
    import _cycles
    if not _cycles.set_device_override("OPTIX"):
        raise RuntimeError("Blender could not enable Cycles OptiX")
    groups = plan["groups"] if args.groups is None else args.groups
    if args.first_group < 0 or groups < 1 or args.first_group + groups > plan["groups"]:
        parser.error("Requested groups must fit inside the collection plan")
    run_collection(config, args.output, count=groups * len(config["scenarios"]), seed=plan["seed"],
                   legacy=False, first_group=args.first_group,
                   frame_sampler=lambda cfg, layout, case, seed: make_frame(cfg, layout, case, seed, spec))


if __name__ == "__main__":
    main()
