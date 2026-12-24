"""Explain finite candidate labels. This scene data is never a policy input."""
import math

import numpy as np

from .paths import arc, curvatures, samples, sweep_margin, world_to_body
from .motion import enabled, names, Trace, validate as validate_motions


def first_contact(poses, objects, robot, margin, geometry):
    for index, pose in enumerate(poses):
        for object_index, obj in enumerate(objects):
            if geometry.collides(pose, [obj], robot, margin):
                return {"sample": index, "object_index": object_index}
    return None


def surface_pixels(points, obj, tolerance):
    """Match first-hit RGB-aligned depth points to a registered solid surface."""
    q = points - [obj["x"], obj["y"], obj.get("height", 2 * obj.get("radius", 0.)) / 2]
    height = obj.get("height", 2 * obj.get("radius", 0.))
    if obj["shape"] == "sphere":
        return abs(np.linalg.norm(q, axis=1) - obj["radius"]) <= tolerance
    if obj["shape"] == "cylinder":
        distances = np.c_[np.linalg.norm(q[:, :2], axis=1) - obj["radius"], abs(q[:, 2]) - height / 2]
    else:
        c, s = math.cos(obj.get("yaw", 0.)), math.sin(obj.get("yaw", 0.))
        local = np.c_[q[:, 0] * c + q[:, 1] * s, -q[:, 0] * s + q[:, 1] * c, q[:, 2]]
        distances = abs(local) - [obj["length"] / 2, obj["width"] / 2, height / 2]
    return (distances.max(axis=1) <= tolerance) & (abs(distances).min(axis=1) <= tolerance)


def physical_sweep(pose, objects, spec, direction, possible_contacts, geometry, trace=None):
    """Certify clear intervals, refining close passes instead of adding 2.5cm.

    Every body point moves by at most ds + body_radius * abs(dyaw). An
    inflated midpoint rectangle therefore encloses an entire time interval.
    If it intersects, refine; only an actual sampled overlap means blocked.
    Unresolved sub-resolution near-contact is excluded, never guessed clear.
    """
    robot = spec["robot"]
    distance = spec["paths"]["distance_m"]
    k = curvatures(spec)[direction] if trace is None else 0.
    local_at = (lambda t: arc(k, distance*t)) if trace is None else trace.at
    bound_per_fraction = distance * (1 + math.hypot(robot["length_m"], robot["width_m"]) / 2 * abs(k)) if trace is None else trace.bound
    resolution = spec["collision_resolution_m"]
    c, s = math.cos(pose["yaw"]), math.sin(pose["yaw"])

    def at(t):
        x, y, yaw = local_at(t).tolist()
        return dict(x=pose["x"] + c*x - s*y, y=pose["y"] + s*x + c*y, yaw=pose["yaw"] + yaw)

    def interval(a, b, obj):
        t = (a + b) / 2
        mid = at(t)
        bound = bound_per_fraction * (b - a) / 2
        if not geometry.collides(mid, [obj], robot, bound):
            return "clear", None
        if geometry.collides(mid, [obj], robot, 0.):
            return "blocked", t
        if bound <= resolution:
            return "unresolved", t
        left = interval(a, t, obj)
        if left[0] == "blocked":
            return left
        right = interval(t, b, obj)
        if right[0] == "blocked":
            return right
        return left if left[0] == "unresolved" else right

    contacts, unresolved = [], []
    count = len(samples(spec, direction)) - 1 if trace is None else trace.count
    for entry in possible_contacts:
        i, result = entry["object_index"], ("clear", None)
        obj = objects[i]
        for step in range(count + 1):
            if geometry.collides(at(step / count), [obj], robot, 0.):
                result = ("blocked", step / count)
                break
        if result[0] != "blocked":
            for step in range(count):
                status = interval(step / count, (step + 1) / count, obj)
                if status[0] == "blocked":
                    result = status
                    break
                if status[0] == "unresolved":
                    result = status
        if result[0] != "clear":
            item = {"object_index": i, "fraction": result[1], "pose": local_at(result[1]).tolist()}
            (contacts if result[0] == "blocked" else unresolved).append(item)
    return {"status": "blocked" if contacts else "unresolved" if unresolved else "clear",
            "contacts": contacts, "unresolved": unresolved, "resolution_m": resolution}


def collision_diagnostics(pose, objects, camera, spec, geometry, cloud=None, semantic=None, motions=None):
    """Use the same world-space poses as labeling, with a separate body test.

    body_contact reports sampled overlap without the configured safety margin;
    it is a diagnostic, not a continuous-collision certificate. Pivot sweeps
    are a comparison only and never replace the controller's forward arcs.
    """
    c, s = math.cos(pose["yaw"]), math.sin(pose["yaw"])

    def world_poses(local):
        return [dict(x=pose["x"] + c*x - s*y, y=pose["y"] + s*x + c*y,
                     yaw=pose["yaw"] + yaw) for x, y, yaw in local]

    observed_indices = np.array([], dtype=int) if cloud is None else np.flatnonzero(np.isin(semantic.ravel(), [2, 5]) & (cloud[:, 2] > .005))
    observed = np.zeros((0, 3)) if cloud is None else cloud[observed_indices]
    evidence = [surface_pixels(observed, obj, spec["observability"]["depth_tolerance_m"])
                if obj.get("collidable", True) else np.zeros(len(observed), dtype=bool) for obj in objects]
    if enabled(spec):
        validate_motions(np.asarray(motions)[None], spec, batch=1)
    candidates = []
    for d, name in enumerate(names(spec)):
        trace = Trace(motions[d], spec) if enabled(spec) else None
        local = (samples(spec, d) if trace is None else trace.samples()).tolist()
        margin = sweep_margin(spec, d) if trace is None else spec["robot"]["clearance_margin_m"] + trace.bound/trace.count/2
        world = world_poses(local)
        contacts = []
        for i, obj in enumerate(objects):
            contact = first_contact(world, [obj], spec["robot"], margin, geometry)
            if contact is not None:
                contacts.append({"sample": contact["sample"], "object_index": i})
        contacts.sort(key=lambda item: (item["sample"], item["object_index"]))
        contact = contacts[0] if contacts else None
        visible = np.zeros(len(observed), dtype=bool)
        for item in contacts:
            visible |= evidence[item["object_index"]]
        physical = None
        if spec.get("collision_geometry_rule") == "physical-swept-body-v1":
            physical = physical_sweep(pose, objects, spec, d, contacts, geometry, trace)
            visible[:] = False
            for item in physical["contacts"]:
                visible |= evidence[item["object_index"]]
        candidates.append({"direction": name, "poses": local,
                           "motion": None if trace is None else np.asarray(motions[d]).tolist(),
                           "margin_m": margin, "margin_contact": contact,
                           "contacts": contacts, "visible_cause_pixels": int(visible.sum()),
                           "physical_sweep": physical,
                           "body_contact": first_contact(world, objects, spec["robot"], 0., geometry),
                           "initial_margin_overlap": contact is not None and contact["sample"] == 0})
    radius = math.hypot(spec["robot"]["length_m"], spec["robot"]["width_m"]) / 2
    angle = math.radians(spec["paths"]["turn_deg"])
    count = max(2, math.ceil(abs(spec["paths"]["turn_deg"])))
    margin = spec["robot"]["clearance_margin_m"] + radius * abs(angle) / count / 2
    pivots = []
    for sign in (1, -1):
        local = [[0., 0., sign * angle * i / count] for i in range(count + 1)]
        world = world_poses(local)
        pivots.append({"margin_contact": first_contact(world, objects, spec["robot"], margin, geometry),
                       "body_contact": first_contact(world, objects, spec["robot"], 0., geometry)})
    local_objects = []
    for i, obj in enumerate(objects):
        xy = world_to_body([[obj["x"], obj["y"]]], pose)[0].tolist()
        ids = observed_indices[evidence[i]]
        bbox = [int((ids % camera["width"]).min()), int((ids // camera["width"]).min()),
                int((ids % camera["width"]).max()) + 1, int((ids // camera["width"]).max()) + 1] if len(ids) else None
        local_objects.append({"index": i, "name": obj.get("name", "scene_object_" + str(i)),
                              "shape": obj["shape"], "xy": xy, "yaw": obj.get("yaw", 0.) - pose["yaw"],
                              "length": obj.get("length", 0.), "width": obj.get("width", 0.),
                              "radius": obj.get("radius", 0.), "collidable": obj.get("collidable", True),
                              "visible_pixels": int(evidence[i].sum()), "visible_bbox_px": bbox})
    return {"version": "candidate-contact-audit-v1", "frame": "body-x-forward-y-left-metres",
            "robot": {k: spec["robot"][k] for k in ("length_m", "width_m")},
            "camera_xy": world_to_body([[row[3] for row in camera["world_from_camera_blender"][:3]]], pose)[0].tolist(),
            "visibility_method": "first-hit-depth-surface-match-v1",
            "objects": local_objects, "candidates": candidates, "pivot_comparison": pivots}
