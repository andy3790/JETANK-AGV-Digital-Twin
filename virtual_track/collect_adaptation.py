# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender-only, paired scene collection for the original image-space models."""
import argparse
import copy
import json
import math
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "virtual_track"))
import bpy
import numpy as np
from mathutils import Vector

from baseline_training.contract import digest, file_hash
from camera_effects import jpeg_preview
from geometry import advance_path, initial_pose_clear, load_config, nearest_path, sample_frame, sample_layout, swept_actions
from renderer import actual_pose_and_obstacles, build_scene, camera_model, project, read_rgb, render_sensor_rgb, write_png


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def eevee(config):
    options = {i.identifier for i in bpy.context.scene.render.bl_rna.properties["engine"].enum_items}
    config["render"]["engine"] = "BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in options else "BLENDER_EEVEE"


def road_target(frame, config, semantic):
    """Project a visible route point at the same 49%-height row as original labels."""
    scene = bpy.context.scene
    pose, _ = actual_pose_and_obstacles(scene)
    near = nearest_path(frame["layout"]["points"], [pose["x"], pose["y"]])
    model = camera_model(config, frame)
    row_y = 224 * .49
    previous = None
    for distance in np.linspace(.08, .75, 90):
        point = advance_path(frame["layout"]["points"], near[1], near[2], float(distance))
        uv = project(point, scene.camera, model)
        if uv is not None and previous is not None and (uv[1] - row_y) * (previous[1][1] - row_y) <= 0:
            lo, hi = previous[0], float(distance)
            before = previous[1][1] - row_y
            for _ in range(16):
                mid = (lo + hi) / 2
                point = advance_path(frame["layout"]["points"], near[1], near[2], mid)
                p = project(point, scene.camera, model)
                if (p[1] - row_y) * before > 0:
                    lo = mid
                else:
                    hi = mid
            if 0 <= p[0] < 224:
                origin = scene.camera.matrix_world.translation
                delta = Vector(point) - origin
                hit, location, _, _, obj, _ = scene.ray_cast(bpy.context.evaluated_depsgraph_get(), origin, delta.normalized(), distance=delta.length + .02)
                side = config["track"]["map_side_m"]
                ix = min(semantic.shape[1] - 1, max(0, int((point[0] / side + .5) * semantic.shape[1])))
                iy = min(semantic.shape[0] - 1, max(0, int((.5 - point[1] / side) * semantic.shape[0])))
                if hit and obj.name == "Square_Mat" and (location - Vector(point)).length < .018 and semantic[iy, ix] == 1:
                    return [(round(p[0] / 224 * 100) - 50) / 50, -.02], list(point), list(p)
        previous = (float(distance), uv) if uv is not None else None
    return None, None, None


def visible_object(name, frame, config):
    scene = bpy.context.scene
    obj = scene.objects[name]
    model = camera_model(config, frame)
    origin = scene.camera.matrix_world.translation
    for height in (.2, .5, .8):
        target = Vector((obj.location.x, obj.location.y, obj.dimensions.z * height))
        uv = project(target, scene.camera, model)
        if uv is not None and 4 <= uv[0] < 220 and 4 <= uv[1] < 220:
            delta = target - origin
            hit, _, _, _, actual, _ = scene.ray_cast(bpy.context.evaluated_depsgraph_get(), origin, delta.normalized(), distance=delta.length + .02)
            if hit and actual.name == name:
                return True
    return False


def obstacle(rng, pose, name, lateral):
    distance = rng.uniform(.48, .58) if name == "paired_side" else rng.uniform(.32, .39)
    kind = rng.choice(["box", "cylinder", "sphere", "board"])
    radius = rng.uniform(.035, .065)
    palette = [[.04,.42,.32], [.8,.75,.65], [.03,.03,.035], [.65,.14,.04], [.04,.15,.65], [.5,.04,.25]]
    return {"name": name, "shape": kind,
            "x": pose["x"] + distance * math.cos(pose["yaw"]) - lateral * math.sin(pose["yaw"]),
            "y": pose["y"] + distance * math.sin(pose["yaw"]) + lateral * math.cos(pose["yaw"]),
            "yaw": rng.uniform(-math.pi, math.pi), "length": rng.uniform(.08, .14),
            "width": .015 if kind == "board" else rng.uniform(.06, .12),
            "height": 2 * radius if kind == "sphere" else rng.uniform(.10, .22),
            "radius": radius, "color": rng.choice(palette), "collidable": True}


def build_group(config, seed):
    for attempt in range(32):
        used = seed + attempt * 1000000
        rng = random.Random(used + 55)
        frame = sample_frame(config, sample_layout(config, used), "on_track", used + 10000)
        yaw = frame["pose"]["yaw"]
        lateral = rng.uniform(-.075, .075)
        frame["pose"]["x"] -= lateral * math.sin(yaw)
        frame["pose"]["y"] += lateral * math.cos(yaw)
        frame["pose"]["yaw"] += rng.uniform(-.32, .32)
        frame["objects"] = [obstacle(rng, frame["pose"], "paired_blocker", rng.uniform(-.04, .04)),
                            obstacle(rng, frame["pose"], "paired_side", rng.choice([-1, 1]) * rng.uniform(.22, .27))]
        build_scene(frame, config)
        scene = bpy.context.scene
        for name in ("paired_blocker", "paired_side"):
            scene.objects[name].hide_render = True
        bpy.context.view_layer.update()
        pose, objects = actual_pose_and_obstacles(scene)
        if not initial_pose_clear(pose, objects, config, frame["layout"]["camera"]) or not swept_actions(pose, objects, config)["straight"]:
            continue
        scene.objects["paired_blocker"].hide_render = False
        bpy.context.view_layer.update()
        pose, objects = actual_pose_and_obstacles(scene)
        positive_valid = (initial_pose_clear(pose, objects, config, frame["layout"]["camera"])
                and not swept_actions(pose, objects, config)["straight"]
                and visible_object("paired_blocker", frame, config))
        scene.objects["paired_blocker"].hide_render = True
        scene.objects["paired_side"].hide_render = False
        bpy.context.view_layer.update()
        pose, objects = actual_pose_and_obstacles(scene)
        if positive_valid and swept_actions(pose, objects, config)["straight"] and visible_object("paired_side", frame, config):
            return frame
    raise RuntimeError("Could not build a visible collision/free pair: " + str(seed))


def collect(plan, output, pilot=False):
    output.mkdir(parents=True, exist_ok=False)
    (output / "images").mkdir()
    config = load_config()
    config["track"]["routes"] = ["outer"]
    config["randomization"].update(obstacle_count=[0, 0], illumination_gain_range=[.75, 1.25],
                                    camera_height_jitter_m=.003, camera_pitch_jitter_deg=1.5, fov_jitter_deg=.5)
    eevee(config)
    semantic = np.rint(read_rgb(ROOT / "virtual_track" / config["appearance"]["mat_semantic"])[..., 0] * 255).astype(np.uint8)
    write(output / "config.json", config)
    write(output / "plan.json", plan)
    rows = []
    started = time.perf_counter()
    for split, settings in plan["splits"].items():
        for index in range(min(settings["groups"], 2) if pilot else settings["groups"]):
            group = split + "_%04d" % index
            frame = build_group(config, settings["seed_start"] + index)
            scene = bpy.context.scene
            for variant in plan["variants"]:
                scene.objects["paired_blocker"].hide_render = variant != "blocked"
                scene.objects["paired_side"].hide_render = variant != "side_object"
                bpy.context.view_layer.update()
                pose, objects = actual_pose_and_obstacles(scene)
                collision = int(swept_actions(pose, objects, config)["straight"])
                assert collision == (0 if variant == "blocked" else 1), (group, variant)
                target, world, uv = road_target(frame, config, semantic)
                _, rgb, _ = render_sensor_rgb(scene, frame, config, scratch=str(output))
                rgb, _ = jpeg_preview(rgb, config["jpeg"], output)
                path = output / "images" / (group + "_" + variant + ".png")
                write_png(path, rgb)
                rows.append({"path": path.relative_to(ROOT).as_posix(), "sha256": file_hash(path), "split": split,
                             "group": group, "variant": variant, "layout_seed": frame["layout"]["layout_seed"],
                             "frame_seed": frame["seed"], "pose": pose, "camera": frame["layout"]["camera"],
                             "collision_target": collision, "obstacle_visible": variant == "blocked",
                             "side_object_visible": variant == "side_object" and visible_object("paired_side", frame, config),
                             "road_target": target, "road_visible": target is not None,
                             "road_point_world": world, "road_uv": uv, "synthetic_objects": frame["objects"]})
            if index % 8 == 0:
                print("PAIRED_DATA " + json.dumps({"split": split, "groups": index + 1, "images": len(rows)}), flush=True)
            write(output / "manifest.json", {"status": "running", "rows": rows})
    result = {"status": "complete", "version": plan["version"], "plan_hash": digest(plan), "config_hash": digest(config),
              "dataset_hash": digest(rows), "blender": bpy.app.version_string, "renderer": "eevee", "rows": rows,
              "scope": "synthetic labels only; existing map; paired variants grouped by split",
              "source_hashes": {p.relative_to(ROOT).as_posix(): file_hash(p) for p in [Path(__file__), ROOT / "virtual_track/geometry.py", ROOT / "virtual_track/renderer.py"]},
              "wall_seconds": time.perf_counter() - started}
    write(output / "manifest.json", result)
    print("PAIRED_COMPLETE " + str(output), flush=True)


def diagnose(output):
    output.mkdir(parents=True, exist_ok=False)
    source = ROOT / "virtual_track/evaluations/real_baseline_20261114_clear/episode_000_on_track"
    config = json.loads((source / "config.json").read_text())
    frame = json.loads((source / "scene.json").read_text())["frame"]
    row = json.loads((source / "trajectory.jsonl").read_text().splitlines()[-1])
    frame["pose"] = row["pose"]
    eevee(config)
    records = []
    for name, saturation, gain in [("original", 1., 1.), ("mat_grayscale", 0., 1.),
                                    ("mat_saturated", 1.5, 1.), ("darker", 1., .75), ("brighter", 1., 1.25)]:
        altered = copy.deepcopy(frame)
        altered["layout"]["illumination_gain"] *= gain
        build_scene(altered, config)
        mat = bpy.data.materials["Actual printed paper and folds"]
        nodes, links = mat.node_tree.nodes, mat.node_tree.links
        bsdf = nodes.get("Principled BSDF")
        link = bsdf.inputs["Base Color"].links[0]
        output_socket = link.from_socket
        links.remove(link)
        hsv = nodes.new("ShaderNodeHueSaturation")
        hsv.inputs["Saturation"].default_value = saturation
        links.new(output_socket, hsv.inputs["Color"])
        links.new(hsv.outputs["Color"], bsdf.inputs["Base Color"])
        _, rgb, _ = render_sensor_rgb(bpy.context.scene, altered, config, scratch=str(output))
        rgb, _ = jpeg_preview(rgb, config["jpeg"], output)
        path = output / (name + ".png")
        write_png(path, rgb)
        pose, objects = actual_pose_and_obstacles(bpy.context.scene)
        records.append({"name": name, "path": path.relative_to(ROOT).as_posix(), "mat_saturation": saturation,
                        "lighting_multiplier": gain, "straight_clear": swept_actions(pose, objects, config)["straight"]})
    write(output / "probes.json", {"scope": "diagnostic intervention only; never training or heldout testing", "records": records})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["collect", "diagnose"])
    parser.add_argument("--plan", type=Path, default=ROOT / "baseline_training/adaptation_plan.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    if args.mode == "diagnose":
        diagnose(args.output.resolve())
    else:
        collect(json.loads(args.plan.read_text()), args.output.resolve(), args.pilot)
