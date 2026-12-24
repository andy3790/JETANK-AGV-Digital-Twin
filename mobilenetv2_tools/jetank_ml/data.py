"""Canonical dataset, conservative simulator adapter and session-level splits."""
from collections import Counter, defaultdict
import importlib.util
import math
import os
from pathlib import Path
import random
import sys

import numpy as np
from PIL import Image

from .common import action_conditioned, candidate_names, ROOT, collision_training_states, coordinate_key, pixel_waypoints, simulator_collision_truth, visible_collision_cause, digest, file_hash, read_json, read_jsonl, require_new, resolve_image, validate_contract, write_json, write_jsonl
from .camera import pixels_to_ground, rays, visible, world_camera
from .paths import inside_sweep, new_swept_ground, samples, sweep_margin, world_to_body


def empty_labels(spec=None):
    n = len(candidate_names(spec)) if spec is not None else 3
    return {"collision": [None] * n, "collision_valid": [False] * n,
            coordinate_key(spec or {}): [None] * 3, "waypoint_valid": [False] * 3,
            "waypoint_visible": [None] * 3, "waypoint_visible_valid": [False] * 3,
            "road_visible": None, "road_visible_valid": False}


def save_manifest(output, rows, spec, provenance):
    output = Path(output)
    require_new(output)
    write_jsonl(output, rows)
    write_json(output.with_suffix(".meta.json"), {
        "contract": spec, "contract_hash": digest(spec), "manifest_sha256": file_hash(output),
        "dataset_version": digest(rows),
        "split_version": digest(sorted((r["id"], r["split"], r["session_id"]) for r in rows)),
        "provenance": provenance})


def metadata(manifest, spec):
    meta = read_json(Path(manifest).with_suffix(".meta.json"))
    if meta["contract_hash"] != digest(spec) or meta["contract_hash"] != digest(meta["contract"]):
        raise ValueError("Dataset contract differs from the requested contract")
    if meta["manifest_sha256"] != file_hash(manifest):
        raise ValueError("Manifest changed without versioning; use the import/split/annotation tools")
    return meta


def dataset_contract(manifest):
    spec = validate_contract(read_json(Path(manifest).with_suffix(".meta.json"))["contract"])
    metadata(manifest, spec)
    return spec


def validate(manifest, spec, check_images=True):
    coords = coordinate_key(spec)
    metadata(manifest, spec)
    rows = read_jsonl(manifest)
    if not rows:
        raise ValueError("Empty dataset")
    ids, sessions, image_splits, obstacle_splits = set(), {}, {}, defaultdict(set)
    counts = {"splits": Counter(), "sources": Counter(), "collision": Counter(), "collision_excluded": 0, "scenarios": Counter(), "waypoints": 0, "waypoint_visibility": 0, "road_visibility": 0}
    for row in rows:
        if row["id"] in ids:
            raise ValueError("Duplicate id: " + row["id"])
        ids.add(row["id"])
        if row["source"] not in ("real", "synthetic") or row["split"] not in ("train", "val", "test"):
            raise ValueError("Invalid source/split")
        if not row["session_id"] or not row["camera_version"] or row["path_version"] != spec["path_version"] or row["route_id"] != spec["route_id"]:
            raise ValueError("Missing or incompatible session/camera/path/route: " + row["id"])
        if row["preprocess_version"] != spec["preprocess_version"]:
            raise ValueError("Preprocessing version mismatch")
        group = (row["source"], row["session_id"])
        if group in sessions and sessions[group] != row["split"]:
            raise ValueError("Session leakage across splits: " + str(group))
        sessions[group] = row["split"]
        for instance in row.get("obstacle_instances", []):
            obstacle_splits[instance].add(row["split"])
        lab = row["labels"]
        if action_conditioned(spec):
            from .motion import validate as validate_motions
            validate_motions(np.asarray(row.get("motions"))[None], spec, batch=1)
            if row.get("ego_state_source") == "unmeasured_placeholder_road_only" and any(lab["collision_valid"]):
                raise ValueError("Real collision labels require a recorded ego state, not a road-only placeholder")
        if not pixel_waypoints(spec) and row["source"] == "real" and any(lab["waypoint_valid"]) and row.get("calibration_status") != "measured":
            raise ValueError("Real metric waypoints require measured camera calibration")
        if ("waypoints_m" if pixel_waypoints(spec) else "waypoints_px") in lab:
            raise ValueError("Mixed waypoint coordinate units")
        for key in ("collision", "collision_valid", coords, "waypoint_valid", "waypoint_visible", "waypoint_visible_valid"):
            expected = len(candidate_names(spec)) if key.startswith("collision") else 3
            if len(lab[key]) != expected:
                raise ValueError("Label count differs from contract: " + key)
        for key in ("collision_valid", "waypoint_valid", "waypoint_visible_valid"):
            if not all(type(v) is bool for v in lab[key]):
                raise ValueError("Validity masks must contain booleans")
        if type(lab["road_visible_valid"]) is not bool:
            raise ValueError("road_visible_valid must be boolean")
        for i in range(len(candidate_names(spec))):
            if lab["collision_valid"][i]:
                if type(lab["collision"][i]) is not int or lab["collision"][i] not in (0, 1, 2):
                    raise ValueError("Valid collision labels must be clear=0, blocked=1, unknown=2")
                if simulator_collision_truth(spec) and row["source"] == "synthetic" and lab["collision"][i] == 2:
                    raise ValueError("Complete simulator geometry supplies clear/blocked truth, not visibility-derived unknown")
                counts["collision"][spec["states"][lab["collision"][i]]] += 1
            elif lab["collision"][i] is not None:
                raise ValueError("Missing collision annotation must be null")
            else:
                counts["collision_excluded"] += 1
            if visible_collision_cause(spec) and row["source"] == "synthetic":
                evidence = row.get("annotation_audit", {}).get("collision_geometry", {}).get("candidates", [])
                if len(evidence) != len(candidate_names(spec)) or evidence[i].get("physical_sweep") is None:
                    raise ValueError("Visible-cause synthetic labels require physical sweep evidence")
                if action_conditioned(spec) and not np.array_equal(evidence[i].get("motion"), row["motions"][i]):
                    raise ValueError("Motion label/evidence mismatch")
                state = evidence[i]["physical_sweep"]["status"]
                if lab["collision_valid"][i] and (lab["collision"][i] == 0 and state != "clear" or
                        lab["collision"][i] == 1 and (state != "blocked" or evidence[i]["visible_cause_pixels"] < spec["observability"]["min_obstacle_pixels"])):
                    raise ValueError("Collision label conflicts with physical/visible-cause evidence")
        for i in range(3):
            if lab["waypoint_visible_valid"][i]:
                if type(lab["waypoint_visible"][i]) is not bool:
                    raise ValueError("Visibility annotation must be boolean")
                counts["waypoint_visibility"] += 1
            elif lab["waypoint_visible"][i] is not None:
                raise ValueError("Missing visibility must be null")
            if lab["waypoint_valid"][i]:
                pt = lab[coords][i]
                if not lab["waypoint_visible_valid"][i] or lab["waypoint_visible"][i] is not True:
                    raise ValueError("Invisible or unannotated waypoints cannot supervise coordinates")
                if not isinstance(pt, list) or len(pt) != 2 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in pt):
                    raise ValueError("Coordinates must be two finite values in contract units")
                if pixel_waypoints(spec) and (not 0 <= pt[0] < 224 or abs(pt[1] - spec["waypoint_rows_px"][i]) > .01):
                    raise ValueError("Pixel waypoint must lie on its fixed image row within the image")
                counts["waypoints"] += 1
            elif lab[coords][i] is not None:
                raise ValueError("Invalid waypoint coordinates must be null, not zero or hidden truth")
        if lab["road_visible_valid"]:
            if type(lab["road_visible"]) is not bool:
                raise ValueError("Road visibility must be boolean")
            counts["road_visibility"] += 1
            if not lab["road_visible"] and any(v is True for v in lab["waypoint_visible"]):
                raise ValueError("A visible target implies the selected road is visible")
        elif lab["road_visible"] is not None:
            raise ValueError("Missing road visibility must be null")
        if check_images:
            path = resolve_image(manifest, row)
            with Image.open(path) as img:
                if img.size != (224, 224) or img.mode != "RGB":
                    raise ValueError("Image must be RGB 224x224: " + str(path))
            sha = file_hash(path)
            if row.get("image_sha256") and row["image_sha256"] != sha:
                raise ValueError("Image content changed: " + row["id"])
            if sha in image_splits and image_splits[sha] != row["split"]:
                raise ValueError("Duplicate image leakage across splits")
            image_splits[sha] = row["split"]
        counts["splits"][row["split"]] += 1
        counts["sources"][row["source"]] += 1
        counts["scenarios"][row.get("scenario", "unspecified")] += 1
    warnings = []
    if not all(counts["splits"].get(s, 0) for s in ("train", "val", "test")):
        warnings.append("One or more splits are empty; training/evaluation needs separate sessions")
    if any(len(v) > 1 for v in obstacle_splits.values()):
        raise ValueError("Obstacle instance leakage; re-split connected sessions with the split tool")
    if not counts["collision"].get("clear"):
        warnings.append("No collision-free candidates in the selected scenes; inspect scenario/path geometry." if simulator_collision_truth(spec) else
                        "No observable clear labels. Current camera coverage may be insufficient for this footprint/horizon; do not lower the coverage threshold just to create clear labels.")
    if counts["sources"].get("real", 0) == 0:
        warnings.append("Synthetic-only data; actual driving quality has not been established")
    return {"rows": len(rows), "sessions": len(sessions), "contract_hash": digest(spec), "counts": counts, "warnings": warnings}


def base_row(image, output, row_id, session, source, spec, camera_version):
    return {"id": row_id, "image": Path(os.path.relpath(image, Path(output).resolve().parent)).as_posix(),
            "image_sha256": file_hash(image), "source": source, "session_id": session,
            "camera_version": camera_version, "preprocess_version": spec["preprocess_version"],
            "path_version": spec["path_version"], "route_id": spec["route_id"], "split": "train",
            "obstacle_types": [], "obstacle_instances": [], "labels": empty_labels(spec)}


def import_real(folder, output, spec, session, camera_version):
    files = sorted(p for p in Path(folder).resolve().rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    rows = []
    for image in files:
        row = base_row(image, output, session + "/" + image.relative_to(Path(folder).resolve()).as_posix(), session, "real", spec, camera_version)
        if action_conditioned(spec):
            from .motion import candidates
            row["motions"] = candidates(spec, [0., 0.]).tolist()
            row["ego_state_source"] = "unmeasured_placeholder_road_only"
        row["calibration_status"] = "unmeasured"
        row["legacy_hint"] = {"folder": image.parent.name, "filename": image.name, "usable_as_new_labels": False}
        rows.append(row)
    if not rows:
        raise ValueError("No images found")
    save_manifest(output, rows, spec, {"imported_from": str(Path(folder).resolve()), "legacy_labels": "not promoted to new multi-direction/metric labels"})
    return validate(output, spec)


def simulator_module():
    path = ROOT.parent / "virtual_track" / "geometry.py"
    module_spec = importlib.util.spec_from_file_location("jetank_virtual_geometry", str(path))
    module = importlib.util.module_from_spec(module_spec)
    sys.path.insert(0, str(path.parent))
    try:
        module_spec.loader.exec_module(module)
    finally:
        sys.path.pop(0)
    return module


def visible_route_pixels(cloud, semantic, depth, path, line_width, tolerance):
    """Count first-hit road pixels on the selected route's continuous ribbon.

    Checking only polyline vertices loses short visible sections between vertices.
    Semantic/depth evidence excludes occluders; distance to the selected route
    excludes a different branch. No hidden surface contributes a pixel.
    """
    road = ((semantic.ravel() == 1) & (depth.ravel() > 0)
            & (abs(cloud[:, 2] - 0.003) <= tolerance))
    xy = cloud[road, :2]
    on_route = np.zeros(len(xy), dtype=bool)
    path = np.asarray(path, dtype=np.float64)[:, :2]
    for a, b in zip(path, np.roll(path, -1, axis=0)):
        ab = b - a
        length2 = float(ab @ ab)
        if length2 <= 1e-16:
            continue
        fraction = np.clip((xy - a) @ ab / length2, 0, 1)
        delta = xy - (a + fraction[:, None] * ab)
        on_route |= np.sum(delta * delta, axis=1) <= (line_width / 2) ** 2
    return int(on_route.sum())


def route_waypoints(path, pose, spec, sim=None):
    """Use the same versioned target geometry as the raw simulator collector."""
    sim = sim or simulator_module()
    points, sign, preference = sim.route_targets(path, pose, spec["waypoint_distances_m"], spec.get("waypoint_direction"))
    return None if points is None else np.asarray(points), sign, preference


def collision_label(blocked, ground_coverage, observed_hits, spec):
    """Scene truth is label-only; v6 also conditions on planned/ego motion."""
    if visible_collision_cause(spec) and blocked and observed_hits < spec["observability"]["min_obstacle_pixels"]:
        return None
    if simulator_collision_truth(spec):
        return 1 if blocked else 0
    return (1 if blocked and observed_hits >= spec["observability"]["min_obstacle_pixels"] else
            (0 if not blocked and ground_coverage >= spec["observability"]["min_ground_coverage"] else 2))


def require_collision_classes(rows, spec, split):
    present = {v for r in rows for v, valid in zip(r["labels"]["collision"], r["labels"]["collision_valid"]) if valid}
    required = collision_training_states(spec)
    if not {spec["states"].index(s) for s in required}.issubset(present):
        raise ValueError("Collision " + split + " needs " + "/".join(required) + " examples. Current labels are insufficient; --max-batches is only for a non-deployable smoke test")


def convert_sim(dataset, output, spec):
    dataset = Path(dataset).resolve()
    sim_config = read_json(dataset / "config.json")
    for key in ("length_m", "width_m", "height_m"):
        if not math.isclose(sim_config["robot"][key], spec["robot"][key], abs_tol=1e-6):
            raise ValueError("Rendered body dimensions differ from the contract; regenerate the virtual dataset: " + key)
    old = read_jsonl(dataset / "labels.jsonl")
    layouts = read_json(dataset / "layouts.json")
    sim = simulator_module()
    rows = []
    grids = [] if action_conditioned(spec) else [new_swept_ground(spec, d) for d in range(3)]
    for record in old:
        if record["route_id"] != spec["route_id"]:
            continue
        row = base_row(dataset / record["files"]["image"], output, dataset.name + "/" + record["id"], dataset.name + "/" + record["group_id"], "synthetic", spec, record.get("camera_response_profile", "unknown"))
        row.update({"split": record["split"], "scenario": record["scenario"], "calibration_status": record.get("geometry_calibration_status", "estimated"), "off_track": record["off_track"]})
        row["obstacle_types"] = sorted(set(o["shape"] for o in record["objects"] if o.get("name", "").startswith("obstacle_")))
        row["obstacle_instances"] = [row["id"] + "/" + o["name"] for o in record["objects"] if o.get("name", "").startswith("obstacle_")]
        pose, cam = record["pose_world_m_rad"], record["camera"]
        if cam.get("projection") != "opencv_fisheye" or (cam["width"], cam["height"]) != (224, 224):
            raise ValueError("Unsupported simulator camera projection/size")
        depth = np.load(dataset / record["files"]["range_depth"], allow_pickle=False)
        with Image.open(dataset / record["files"]["semantic_mask"]) as im:
            sem = np.asarray(im).copy()
        if depth.shape != (224, 224) or sem.shape != (224, 224):
            raise ValueError("Unexpected simulator depth/mask shape")
        transform = world_camera(cam)
        path = layouts[record["group_id"]]["points"]
        route_sign, alignment = None, None
        if pixel_waypoints(spec):
            from .pixel_targets import pixel_route_labels
            pixels, masks, reasons = pixel_route_labels(path, cam, transform, depth, sem, spec)
            vis, uv, xy = np.asarray(masks), pixels, pixels
            target_defined = True
        else:
            pts, route_sign, alignment = route_waypoints(path, pose, spec, sim)
            target_defined = pts is not None
        if not pixel_waypoints(spec) and pts is None:
            vis, uv, xy = np.zeros(3, dtype=bool), [None] * 3, np.zeros((3, 2))
            reasons = ["direction_ambiguous"] * 3
        elif not pixel_waypoints(spec):
            vis, uv, reasons = visible(pts, cam, transform, depth, sem, [1], spec["observability"]["depth_tolerance_m"], with_reasons=True)
            xy, uv = world_to_body(pts, pose), uv.tolist()
        yy, xx = np.indices(depth.shape)
        camera_rays = rays(np.c_[xx.ravel() + 0.5, yy.ravel() + 0.5], cam)
        cloud = (camera_rays * depth.reshape(-1, 1)) @ transform[:3, :3].T + transform[:3, 3]
        route_pixels = visible_route_pixels(cloud, sem, depth, path, record["track_line_width_m"], spec["observability"]["depth_tolerance_m"])
        labels = row["labels"]
        labels.update({coordinate_key(spec): [np.asarray(xy[i]).tolist() if vis[i] else None for i in range(3)], "waypoint_valid": vis.tolist(), "waypoint_visible": vis.tolist() if target_defined else [None] * 3, "waypoint_visible_valid": [target_defined] * 3, "road_visible": bool(vis.any() or route_pixels >= 3), "road_visible_valid": True})
        obstacle_pixels = np.isin(sem.ravel(), [2, 5]) & (depth.ravel() > 0) & (cloud[:, 2] > 0.005) & (cloud[:, 2] <= spec["robot"]["height_m"] + 0.025)
        observed_xy = world_to_body(cloud[obstacle_pixels], pose)
        if action_conditioned(spec):
            # Counterfactual ego states share the image/session split. Scene
            # truth remains in audit/labels; only these five motion values enter ML.
            import copy
            from .motion import candidates
            from .collision_audit import collision_diagnostics
            for context, state in enumerate(spec["motion"]["label_states"]):
                variant = copy.deepcopy(row)
                variant["id"] += "/ego_" + str(context)
                variant["motions"] = candidates(spec, state).tolist()
                variant["ego_state_source"] = "synthetic_counterfactual"
                diagnostic = collision_diagnostics(pose, record["objects"], cam, spec, sim,
                    cloud, np.where(depth > 0, sem, 255), variant["motions"])
                exclusions, truths = [], []
                for d, item in enumerate(diagnostic["candidates"]):
                    status = item["physical_sweep"]["status"]
                    label = collision_label(status == "blocked", 0., item["visible_cause_pixels"], spec)
                    if status == "unresolved":
                        label = None
                    variant["labels"]["collision"][d] = label
                    variant["labels"]["collision_valid"][d] = label is not None
                    truths.append(None if status == "unresolved" else status == "blocked")
                    exclusions.append("near_contact_resolution" if status == "unresolved" else
                                      "blocking_cause_not_visible" if label is None else None)
                variant["annotation_audit"] = {"collision_geometry": diagnostic,
                    "collision_exclusion_reason": exclusions, "swept_collision_truth": truths,
                    "waypoint_uv_px": uv, "waypoint_visibility_reason": reasons,
                    "visible_selected_route_pixels": route_pixels, "scene_truth_is_label_only": True,
                    "ego_state_source": "synthetic_counterfactual", "collision_label_source": spec["collision_label_source"]}
                rows.append(variant)
            continue
        collision_geometry = None
        if simulator_collision_truth(spec):
            from .collision_audit import collision_diagnostics
            collision_geometry = collision_diagnostics(pose, record["objects"], cam, spec, sim,
                                                       cloud, np.where(depth > 0, sem, 255))
        coverage, observed_hits, truths, exclusions = [], [], [], []
        c, s = math.cos(pose["yaw"]), math.sin(pose["yaw"])
        for d in range(3):
            blocked = False
            for x, y, yaw in samples(spec, d):
                p = {"x": pose["x"] + c * x - s * y, "y": pose["y"] + s * x + c * y, "yaw": pose["yaw"] + yaw}
                if sim.collides(p, record["objects"], spec["robot"], sweep_margin(spec, d)):
                    blocked = True
                    break
            ground = grids[d]
            world = np.c_[pose["x"] + c * ground[:, 0] - s * ground[:, 1], pose["y"] + s * ground[:, 0] + c * ground[:, 1], np.full(len(ground), 0.003)]
            ground_vis, _ = visible(world, cam, transform, depth, sem, [0, 1, 3], spec["observability"]["depth_tolerance_m"])
            ratio = float(ground_vis.mean()) if len(ground) else 0.0
            hits = int(inside_sweep(observed_xy, spec, d).sum())
            status = None
            if visible_collision_cause(spec):
                status = collision_geometry["candidates"][d]["physical_sweep"]["status"]
                blocked = status == "blocked"
            evidence_hits = collision_geometry["candidates"][d]["visible_cause_pixels"] if visible_collision_cause(spec) else hits
            state = collision_label(blocked, ratio, evidence_hits, spec)
            if status == "unresolved":
                state = None
            exclusions.append("near_contact_resolution" if status == "unresolved" else "blocking_cause_not_visible" if state is None else None)
            labels["collision"][d], labels["collision_valid"][d] = state, state is not None
            coverage.append(ratio)
            observed_hits.append(hits)
            truths.append(None if status == "unresolved" else blocked)
        truth_key = "swept_collision_truth" if simulator_collision_truth(spec) else "omniscient_blocked_for_audit_only"
        row["annotation_audit"] = {"ground_coverage": coverage, "visible_obstacle_pixels": observed_hits, truth_key: truths, "waypoint_uv_px": uv, "waypoint_visibility_reason": reasons, "route_traversal_sign": route_sign, "heading_direction_preference": alignment, "visible_selected_route_pixels": route_pixels, "road_visibility_method": "visible-selected-route-pixels-v2", "method": spec["observability"]["version"], "collision_label_source": spec.get("collision_label_source", "observable-sweeps-v1")}
        if collision_geometry is not None:
            row["annotation_audit"]["collision_geometry"] = collision_geometry
            row["annotation_audit"]["collision_exclusion_reason"] = exclusions
        rows.append(row)
    save_manifest(output, rows, spec, {"simulator_dataset": str(dataset), "source_labels_sha256": file_hash(dataset / "labels.jsonl"), "source_config_sha256": file_hash(dataset / "config.json"), "source_layouts_sha256": file_hash(dataset / "layouts.json"), "selected_route_only": spec["route_id"], "collision_label_source": spec.get("collision_label_source", "observable-sweeps-v1"), "hidden_truth_not_used_as_visible_labels": not simulator_collision_truth(spec), "hidden_road_coordinates_excluded": True, "scene_truth_is_label_only": True})
    return validate(output, spec)


def rebase_rows(rows, old, new):
    for row in rows:
        row["image"] = Path(os.path.relpath(resolve_image(old, row), Path(new).resolve().parent)).as_posix()
    return rows


def split_manifests(manifests, output, spec, seed=42, heldout_types=()):
    rows = []
    for manifest in manifests:
        metadata(manifest, spec)
        rows.extend(rebase_rows(read_jsonl(manifest), manifest, output))
    # Union sessions that share obstacle instances. Keep whole connected components together.
    parent = {}
    def find(x):
        parent.setdefault(x, x)
        if parent[x] != x:
            parent[x] = find(parent[x])
        return parent[x]
    owner = {}
    for r in rows:
        group = (r["source"], r["session_id"])
        find(group)
        for instance in r.get("obstacle_instances", []):
            if instance in owner:
                parent[find(group)] = find(owner[instance])
            owner[instance] = group
    groups = defaultdict(list)
    for r in rows:
        groups[find((r["source"], r["session_id"]))].append(r)
    heldout = set(heldout_types)
    forced = {g for g, rr in groups.items() if any(heldout.intersection(r.get("obstacle_types", [])) for r in rr)}
    rest = sorted(set(groups) - forced)
    random.Random(seed).shuffle(rest)
    if len(rest) < (2 if forced else 3):
        raise ValueError("Need at least three independent session/instance groups (including held-out groups)")
    nval = max(1, round(len(rest) * 0.1))
    ntest = 0 if forced else max(1, round(len(rest) * 0.1))
    assignments = {g: "test" for g in forced}
    assignments.update({g: "val" if i < nval else ("test" if i < nval + ntest else "train") for i, g in enumerate(rest)})
    for group, rr in groups.items():
        for r in rr:
            r["split"] = assignments[group]
    save_manifest(output, rows, spec, {"inputs": [str(p) for p in manifests], "seed": seed, "heldout_obstacle_types": sorted(heldout), "grouping": "session union obstacle instance"})
    return validate(output, spec)


def apply_annotations(manifest, annotation_file, output, spec, camera_file=None):
    metadata(manifest, spec)
    annotations = read_json(annotation_file)
    if annotations["contract_hash"] != digest(spec):
        raise ValueError("Annotation contract mismatch")
    rows = rebase_rows(read_jsonl(manifest), manifest, output)
    camera = read_json(camera_file) if camera_file else None
    by_id = {r["id"]: r for r in rows}
    for entry in annotations["annotations"]:
        if entry["id"] not in by_id:
            raise ValueError("Unknown image ID: " + entry["id"])
        row = by_id[entry["id"]]
        for key in ("collision", "waypoint_visible", "waypoint_uv_px"):
            if not isinstance(entry.get(key), list) or len(entry[key]) != (len(candidate_names(spec)) if key == "collision" else 3):
                raise ValueError("Annotation count differs from contract: " + key)
        if row["image_sha256"] != entry["image_sha256"]:
            raise ValueError("Image fingerprint mismatch")
        lab = empty_labels(spec)
        previous_pixels = row.get("annotation_audit", {}).get("manual_pixels", [None] * 3)
        for i, state in enumerate(entry["collision"]):
            if state is not None:
                lab["collision"][i], lab["collision_valid"][i] = state, True
        for i, v in enumerate(entry["waypoint_visible"]):
            if v is not None:
                lab["waypoint_visible"][i], lab["waypoint_visible_valid"][i] = v, True
            uv = entry["waypoint_uv_px"][i]
            if v is True and uv is not None and pixel_waypoints(spec):
                if len(uv) != 2 or not all(isinstance(p, (int, float)) and math.isfinite(p) and 0 <= p < 224 for p in uv):
                    raise ValueError("Waypoint pixel outside the image")
                if abs(uv[1] - spec["waypoint_rows_px"][i]) > .01:
                    raise ValueError("Select the point on its fixed image row")
                lab["waypoints_px"][i], lab["waypoint_valid"][i] = uv, True
            elif v is True and uv is not None and camera is not None:
                if camera["status"] != "measured" or camera["camera_version"] != row["camera_version"]:
                    raise ValueError("Metric labels require measured calibration for this camera_version")
                if camera.get("projection") != "opencv_fisheye" or (camera.get("width"), camera.get("height")) != (224, 224):
                    raise ValueError("Calibration must describe the exact 224x224 fisheye output")
                if len(uv) != 2 or not all(0 <= p < 224 for p in uv):
                    raise ValueError("Waypoint pixel outside the image")
                lab["waypoints_m"][i] = pixels_to_ground([uv], camera)[0].tolist()
                lab["waypoint_valid"][i] = True
            elif v is True and uv is not None and camera is None and uv == previous_pixels[i] and row["labels"]["waypoint_valid"][i]:
                # Editing only collision/visibility must not erase an unchanged measured point.
                lab["waypoints_m"][i] = row["labels"]["waypoints_m"][i]
                lab["waypoint_valid"][i] = True
        if entry["road_visible"] is not None:
            lab["road_visible"], lab["road_visible_valid"] = entry["road_visible"], True
        row["labels"] = lab
        row["obstacle_types"] = entry.get("obstacle_types", row.get("obstacle_types", []))
        row["obstacle_instances"] = entry.get("obstacle_instances", row.get("obstacle_instances", []))
        old_camera_sha = row.get("annotation_audit", {}).get("camera_sha256")
        row["annotation_audit"] = {"manual_pixels": entry["waypoint_uv_px"], "camera_sha256": file_hash(camera_file) if camera_file else old_camera_sha, "annotator": annotations.get("annotator", "unspecified")}
        if camera:
            row["calibration_status"] = camera["status"]
    save_manifest(output, rows, spec, {"parent_manifest": file_hash(manifest), "annotations": file_hash(annotation_file)})
    return validate(output, spec)
