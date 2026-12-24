# SPDX-License-Identifier: GPL-3.0-or-later
"""Scenario setup only. No waypoint, mask or obstacle enters the driving policy."""
import math
import random

from geometry import (advance_path, collides, initial_pose_clear, nearest_path,
                      sample_frame, wrap)


def reference_sweep(frame):
    """Nominal tape following from the actual start, in either travel direction."""
    pose = frame["pose"]
    points = frame["layout"]["points"]
    near = nearest_path(points, [pose["x"], pose["y"]])
    if math.cos(pose["yaw"] - near[4]) < 0:
        points = points[::-1]
        near = nearest_path(points, [pose["x"], pose["y"]])

    def at(s):
        x, y, _ = advance_path(points, near[1], near[2], s)
        u, v, _ = advance_path(points, near[1], near[2], s + .01)
        return dict(x=x, y=y, yaw=math.atan2(v-y, u-x))

    start = at(0)

    def samples(distance):
        for i in range(math.ceil(distance/.005)+1):
            s = min(distance, i*.005)
            p = at(s)
            # Gradually remove the sampled launch offset over the first 20 cm.
            weight = max(0., 1-s/.20)
            for key in ("x", "y", "yaw"):
                delta = pose[key]-start[key]
                p[key] += weight*(wrap(delta) if key == "yaw" else delta)
            yield s, p

    return at, samples


def candidate(config, layout, scenario, seed, mode, seconds, speed):
    """Sample a single obstacle along the forward route. Reject unsuitable bends."""
    if mode not in ("block", "side") or scenario not in ("obstacle","on_track","reverse"):
        raise ValueError("Route obstacles require an aligned start")
    # Keep the original pose sampler and material palette. Discard unrelated props.
    clean = dict(config, randomization=dict(config["randomization"], obstacle_count=[0,0]))
    frame = sample_frame(clean, layout, scenario, seed)
    pose = frame["pose"]
    robot = config["robot"]
    rng = random.Random(seed + 82091)
    tau = config["drive"]["time_constant_s"]
    travel = speed*(seconds-tau*(1-math.exp(-seconds/tau))) if tau else speed*seconds
    # A very short run can observe an upcoming hazard before contact is possible.
    distance = min(rng.uniform(.37,.43), max(.27, robot["length_m"]/2 + .035 + travel*rng.uniform(.68,.91)))
    at, samples = reference_sweep(frame)
    anchor = at(distance)
    c, s = math.cos(pose["yaw"]), math.sin(pose["yaw"])
    dx, dy = anchor["x"]-pose["x"], anchor["y"]-pose["y"]
    if c*dx+s*dy < distance-.045 or abs(c*dy-s*dx) > .085:
        return None
    props = frame["objects"] if scenario == "obstacle" else sample_frame(clean, layout, "obstacle", seed)["objects"]
    if not props:
        return None
    obj = props[0]
    sweep = list(samples(max(.32, distance+.18)))
    radius = rng.uniform(.030,.044)
    obj.update(radius=radius, length=2*radius, width=.015 if obj["shape"]=="board" else 2*radius,
               height=2*radius if obj["shape"]=="sphere" else rng.uniform(.085,.155),
               yaw=anchor["yaw"] + (math.pi/2 if obj["shape"]=="board" else 0.))
    half = robot["width_m"]/2
    # Expose part of the tape next to the object even for a blocking trial.
    lateral = (rng.uniform(.055,.083) if mode=="block" else
               half+radius+robot["clearance_margin_m"]+rng.uniform(.015,.045))
    sign = rng.choice([-1,1])
    for shift in (sign*lateral, -sign*lateral):
        obj.update(x=anchor["x"]-shift*math.sin(anchor["yaw"]),
                   y=anchor["y"]+shift*math.cos(anchor["yaw"]))
        if max(abs(obj["x"]),abs(obj["y"])) + math.sqrt(2)*radius > config["track"]["map_side_m"]/2:
            continue
        if not initial_pose_clear(pose,[obj],config,layout["camera"]):
            continue
        forward = c*(obj["x"]-pose["x"]) + s*(obj["y"]-pose["y"])
        if forward < layout["camera"]["forward_offset_m"]+radius+.014:
            continue
        # Also check the launch corridor, including the fixed-centre comparison.
        sideways = c*(obj["y"]-pose["y"]) - s*(obj["x"]-pose["x"])
        radius_bound = radius if obj["shape"] in ("cylinder", "sphere") else math.hypot(obj["width"],obj["length"])/2
        if mode=="side" and abs(sideways) < half + radius_bound + robot["clearance_margin_m"]:
            continue
        if mode=="block" and abs(sideways) > half:
            continue
        margin = robot["clearance_margin_m"]+.004 if mode=="side" else 0.
        contact = next((d for d,p in sweep if collides(p,[obj],robot,margin)), None)
        if mode=="side" and contact is not None:
            continue
        if mode=="block" and (contact is None or contact < .07 or contact > max(.145,travel)):
            continue
        frame["objects"] = [obj]
        frame["placement"] = dict(mode=mode, along_m=distance, lateral_m=shift,
                                  nominal_travel_m=travel, nominal_contact_m=contact,
                                  forward_m=forward, sweep_m=sweep[-1][0])
        return frame
    return None


def prepare_trial(config, layout, scenario, seed, spec, mode, seconds, limit, scratch):
    """Use scene truth only to construct and verify the test, never to drive."""
    import bpy
    import numpy as np
    from camera_effects import jpeg_preview
    from line_assist import observe
    from renderer import (actual_pose_and_obstacles, build_scene, camera_model, make_bvh,
                          render_sensor_rgb, visibility_and_depth)

    speeds = [m["v"] for m in spec["motion"]["candidates"] if 0 < m["v"] <= limit+1e-6]
    if not speeds:
        raise ValueError("No forward motion available for the placement horizon")
    tested = 0
    for attempt in range(384):
        trial_seed = (seed+attempt*104729) % 2147483647
        frame = candidate(config, layout, scenario, trial_seed, mode, seconds, max(speeds))
        if frame is None:
            continue
        tested += 1
        if tested > 16:
            break
        frame.update(initial_frame_seed=seed, sampling_attempts=attempt+1)
        build_scene(frame, config)
        scene = bpy.context.scene
        pose, objects = actual_pose_and_obstacles(scene)
        if not initial_pose_clear(pose, objects, config, layout["camera"]):
            continue
        # Separate the intended obstacle from furniture with the same semantic tag.
        target = scene.objects[frame["objects"][0]["name"]]
        original = target["semantic_id"]
        try:
            target["semantic_id"] = 99
            tree, classes = make_bvh(scene)
        finally:
            target["semantic_id"] = original
        mask, _ = visibility_and_depth(scene.camera, camera_model(config, frame), tree, classes)
        visible = int(np.count_nonzero(mask == 99))
        tape = int(np.count_nonzero(mask == 1))
        if visible < 100 or tape < 80:
            continue
        _, rgb, _ = render_sensor_rgb(scene, frame, config, scratch=str(scratch))
        rgb, _ = jpeg_preview(rgb, config["jpeg"], scratch)
        if observe(rgb, spec["waypoint_rows_px"], None)[3].item() < 0:
            continue
        frame["placement"].update(visible_pixels=visible, tape_pixels=tape,
                                  accepted_seed=trial_seed, attempts=attempt+1)
        return frame, {"placement":frame["placement"]}, rgb
    raise RuntimeError("No visible route obstacle and tape for seed %s, mode %s" % (seed, mode))
