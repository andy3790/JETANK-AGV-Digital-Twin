"""Small orchestration layer around the existing simulator and training contract."""
from collections import Counter
import copy
from datetime import datetime, timezone
import importlib.util
import math
import os
from pathlib import Path
import subprocess
import uuid

import numpy as np

from .camera import project
from .common import action_conditioned, candidate_names, ROOT, collision_training_states, simulator_collision_truth, pixel_waypoints, digest, file_hash, read_json, read_jsonl, require_new, write_json
from .data import convert_sim, split_manifests, validate
from .paths import new_swept_ground

SIMULATOR = ROOT.parent / "virtual_track"
SCENARIOS = ("on_track", "left_departure", "right_departure", "heading_error",
             "reverse", "lost", "obstacle", "black_distractor")


def local_path(value):
    path = Path(value).expanduser()
    return (path if path.is_absolute() else ROOT / path).resolve()


def unique_run(prefix):
    return ROOT / "runs" / (prefix + "_" + datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6])


def readiness(manifest, spec):
    """A minimum training gate, not a claim of data sufficiency or driving safety."""
    manifest = Path(manifest).resolve()
    audit = validate(manifest, spec)
    rows = read_jsonl(manifest)
    splits, blockers, warnings = {}, [], list(audit.get("warnings", []))
    required_states = collision_training_states(spec)
    for split in ("train", "val", "test"):
        selected = [r for r in rows if r["split"] == split]
        classes = Counter()
        directions = {d: Counter() for d in candidate_names(spec)}
        coordinates = 0
        for row in selected:
            lab = row["labels"]
            coordinates += sum(lab["waypoint_valid"])
            for d, value, valid in zip(candidate_names(spec), lab["collision"], lab["collision_valid"]):
                if valid:
                    classes[spec["states"][value]] += 1
                    directions[d][spec["states"][value]] += 1
        splits[split] = {"images": len(selected), "unique_images": len({r["image_sha256"] for r in selected}), "sessions": len({r["session_id"] for r in selected}),
                         "collision": {s: classes[s] for s in spec["states"]},
                         "collision_excluded": sum(not v for r in selected for v in r["labels"]["collision_valid"]),
                         "directions": {d: {s: c[s] for s in spec["states"]} for d, c in directions.items()},
                         "waypoint_coordinates": coordinates,
                         "scenarios": dict(Counter(r.get("scenario", "unspecified") for r in selected))}
        if not selected:
            blockers.append(split + ": no images")
        if split in ("train", "val"):
            missing = [s for s in required_states if not classes[s]]
            if missing:
                blockers.append(split + ": missing collision classes " + ", ".join(missing))
            if not coordinates:
                blockers.append(split + ": no visible waypoint coordinates")
            for d, counts in directions.items():
                if any(not counts[s] for s in required_states):
                    warnings.append(split + "/" + d + ": not all required collision states represented")
    if not any(r["source"] == "real" for r in rows):
        warnings.append("Synthetic-only data: evaluate and fine-tune on separately split real captures before deployment.")
    all_clear = sum(v["collision"]["clear"] for v in splits.values())
    actions = []
    if not all_clear:
        actions.append("No clear labels: inspect scene/path geometry and include collision-free candidates." if simulator_collision_truth(spec) else
                       "No clear labels: inspect camera coverage and candidate swept area before collecting more identical scenes. Do not lower observability thresholds or copy hidden simulator truth.")
    if blockers:
        actions.append("Use mode='demo' for full pipeline verification only. mode='road' can train the road head when road_training_allowed is true; collision/joint training still waits for missing classes.")
    actions.append("Review per-scenario and real-data validation; passing this minimum gate does not certify a model.")
    return {"manifest": str(manifest), "contract_hash": digest(spec), "audit": audit, "splits": splits,
            "training_allowed": not blockers, "required_collision_states": required_states,
            "road_training_allowed": all(splits[s]["images"] and splits[s]["waypoint_coordinates"] for s in ("train", "val", "test")),
            "deployment_ready": False,
            "blockers": blockers, "warnings": warnings, "next_actions": actions}


def camera_coverage(config, spec):
    """No-occlusion ground-coverage ceiling for the nominal mount, not a measurement.

    Intrinsic construction follows virtual_track.camera_effects.model_from_config;
    forward projection uses the same OpenCV fisheye equations as label conversion.
    Jittered mounts invalidate this as a global upper bound.
    """
    if action_conditioned(spec):
        return {"nominal_no_occlusion_upper_bound": {}, "fixed_camera": False,
                "clear_threshold": spec["observability"]["min_ground_coverage"],
                "diagnostic_only": True, "clear_impossible_with_fixed_camera": False,
                "note": "Motion labels use physical scene truth and visible collision causes; coverage is not a clear-label gate."}
    camera = config["camera"]
    w, h = config["image"]["width"], config["image"]["height"]
    cw, ch = camera["capture_width"], camera["capture_height"]
    f = math.hypot(cw, ch) / math.radians(camera["diagonal_fov_deg"])
    fx, fy, cx, cy = camera.get("intrinsics_px") or (f * w / cw, f * h / ch, w / 2, h / 2)
    model = {"width": w, "height": h, "fx": fx, "fy": fy, "cx": cx, "cy": cy,
             "distortion": camera["fisheye_coefficients"]}
    pitch = math.radians(camera["pitch_down_deg"])
    s, c = math.sin(pitch), math.cos(pitch)
    transform = np.array([[0, -s, c, camera["forward_offset_m"]],
                          [-1, 0, 0, camera.get("lateral_offset_m", 0)],
                          [0, -c, -s, camera["height_m"]], [0, 0, 0, 1]])
    fractions = {}
    for index, direction in enumerate(candidate_names(spec)):
        xy = new_swept_ground(spec, index)
        _, valid, _ = project(np.c_[xy, np.full(len(xy), 0.003)], model, transform)
        fractions[direction] = float(valid.mean())
    jitter = config["randomization"]
    fixed = not any(jitter.get(k, 0) for k in ("camera_height_jitter_m", "camera_pitch_jitter_deg", "fov_jitter_deg"))
    threshold = spec["observability"]["min_ground_coverage"]
    return {"nominal_no_occlusion_upper_bound": fractions, "fixed_camera": fixed,
            "clear_threshold": threshold,
            "diagnostic_only": simulator_collision_truth(spec),
            "clear_impossible_with_fixed_camera": not simulator_collision_truth(spec) and fixed and max(fractions.values()) < threshold,
            "note": "Photo-estimated nominal geometry only; actual occlusion can reduce coverage. Not measured hardware."}


def collection_plan(plan_path, spec, count=None, seed=None):
    plan = read_json(plan_path)
    if count is not None:
        plan["count"] = count
    if seed is not None:
        plan["seed"] = seed
    if plan.get("version") != 1 or plan.get("purpose") not in ("pilot", "training"):
        raise ValueError("Plan requires version=1 and purpose='pilot' or 'training'")
    scenarios = plan.get("scenarios", [])
    if not scenarios or len(set(scenarios)) != len(scenarios) or any(s not in SCENARIOS for s in scenarios):
        raise ValueError("Specify unique supported scenarios")
    count = plan.get("count")
    if type(count) is not int or not 3 * len(scenarios) <= count <= 100000 or count % len(scenarios):
        raise ValueError("Count must contain at least three complete scenario/layout groups, up to 100000 images")
    if type(plan.get("seed")) is not int or not 0 <= plan["seed"] < 2147483647:
        raise ValueError("seed must be an integer in 0..2147483646")
    timeout = plan.get("timeout_minutes", 60)
    if not isinstance(timeout, (int, float)) or isinstance(timeout, bool) or not 1 <= timeout <= 1440:
        raise ValueError("timeout_minutes must be 1..1440")
    config_path = local_path(plan.get("simulator_config", "../virtual_track/config.json"))
    config = copy.deepcopy(read_json(config_path))
    expected_image = {"width": 224, "height": 224, "format": "JPEG"}
    if config["camera"].get("projection") != "opencv_fisheye" or any(config["image"].get(k) != v for k, v in expected_image.items()):
        raise ValueError("Expected existing 224x224 JPEG / OpenCV fisheye simulator camera")
    if plan.get("route_id") != spec["route_id"]:
        raise ValueError("Collection route must match the training contract")
    for k in ("length_m", "width_m", "height_m"):
        if not math.isclose(config["robot"][k], spec["robot"][k], abs_tol=1e-6):
            raise ValueError("Robot geometry differs from the training contract: " + k)
    config["track"]["routes"] = [spec["route_id"]]
    config["labels"]["collision_label_source"] = spec.get("collision_label_source", "observable-sweeps-v1")
    if pixel_waypoints(spec):
        # Raw near/far remain legacy reference annotations. Canonical labels are
        # regenerated from the rendered camera/depth/semantic data after capture.
        config["labels"]["canonical_road"] = {"coordinate_version": spec["coordinate_version"], "waypoint_rows_px": spec["waypoint_rows_px"]}
    else:
        config["labels"]["waypoint_direction"] = copy.deepcopy(spec.get("waypoint_direction", {"mode": "stored_order"}))
        config["labels"]["near_lookahead_m"], config["labels"]["far_lookahead_m"] = spec["waypoint_distances_m"][0], spec["waypoint_distances_m"][-1]
    config["scenarios"] = scenarios[:]
    # Every group is split again by the canonical session/instance splitter below.
    config["split_cycle"] = ["train", "val", "test"]
    coverage = camera_coverage(config, spec)
    allowed = plan["purpose"] == "pilot" or not coverage["clear_impossible_with_fixed_camera"]
    preflight = {"plan": plan, "simulator_config": str(config_path), "contract_hash": digest(spec),
                 "config_hash": digest(config), "groups": count // len(scenarios),
                 "collection_allowed": allowed, "camera_coverage": coverage,
                 "reason": "simulator collision truth; camera coverage is diagnostic only" if simulator_collision_truth(spec) else
                           ("pilot collection allowed, audit labels before training" if plan["purpose"] == "pilot" else
                           ("preflight passed; label audit still required" if allowed else
                            "Fixed camera cannot meet the clear coverage threshold. Revisit measured camera/candidate geometry before bulk collection."))}
    return config, preflight


def prepare_dataset(dataset, output, spec, seed=42):
    dataset, output = Path(dataset).resolve(), Path(output).resolve()
    source = read_json(dataset / "manifest.json")
    records = read_jsonl(dataset / "labels.jsonl")
    if source.get("status") != "complete" or len(records) != source.get("requested_count"):
        raise ValueError("Only complete simulator datasets with the expected frame count can be prepared")
    require_new(output)
    output.mkdir(parents=True)
    converted, manifest = output / "converted.jsonl", output / "dataset.jsonl"
    convert_sim(dataset, converted, spec)
    split_manifests([converted], manifest, spec, seed)
    report = readiness(manifest, spec)
    report["source_dataset"] = str(dataset)
    report["source_frames"] = len(records)
    report["selected_route"] = spec["route_id"]
    from .collection_report import write_gallery
    report["gallery"] = str(write_gallery(manifest, report, spec))
    write_json(output / "readiness.json", report)
    # Resolve these paths against the toolkit root, not the collecting PC's home.
    write_json(ROOT / "data" / "latest_collection.json", {
        "manifest": Path(os.path.relpath(manifest, ROOT)).as_posix(),
        "readiness": Path(os.path.relpath(output / "readiness.json", ROOT)).as_posix(),
        "gallery": Path(os.path.relpath(report["gallery"], ROOT)).as_posix(),
        "training_allowed": report["training_allowed"]})
    return report


def collect(plan_path, output, spec, blender=None, count=None, seed=None, progress=None, cycles_device=None):
    config, preflight = collection_plan(plan_path, spec, count, seed)
    if not preflight["collection_allowed"]:
        raise ValueError(preflight["reason"])
    # Reuse Blender discovery without importing bpy or touching its open UI.
    loader = importlib.util.spec_from_file_location("jetank_collection_launcher", SIMULATOR / "launch.py")
    module = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(module)
    executable = module.find_blender(blender)
    output = Path(output).resolve()
    require_new(output)
    output.mkdir(parents=True)
    snapshot = output / "simulator_config.json"
    write_json(snapshot, config)
    write_json(output / "preflight.json", preflight)
    # Unique source-directory names also make the canonical frame/session IDs unique.
    dataset = output / ("frames_" + uuid.uuid4().hex[:12])
    plan = preflight["plan"]
    command = [executable, "--background", "--factory-startup", "--python-exit-code", "1", "--python",
               str(SIMULATOR / "collect.py"), "--", "collect", "--config", str(snapshot),
               "--count", str(plan["count"]), "--seed", str(plan["seed"]), "--output", str(dataset), "--no-legacy"]
    if cycles_device:
        command.extend(["--render-backend", cycles_device])
    sources = {p.name: file_hash(p) for p in SIMULATOR.glob("*.py")}
    status = {"state": "collecting", "started_utc": datetime.now(timezone.utc).isoformat(),
              "command": command, "source_hashes": sources, "dataset": str(dataset), "deployment_ready": False}
    write_json(output / "status.json", status)
    try:
        with (output / "blender.log").open("w", encoding="utf-8") as log:
            process = subprocess.Popen(command, cwd=SIMULATOR, stdout=log, stderr=subprocess.STDOUT,
                                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            try:
                timeout = plan.get("timeout_minutes", 60) * 60
                if progress:
                    import time
                    deadline = time.monotonic() + timeout
                    with (output / "blender.log").open(encoding="utf-8", errors="replace") as reader:
                        while True:
                            done = process.poll() is not None
                            for line in reader:
                                if line.startswith("JETANK_CYCLES ") or (line.startswith("PJT8 ") and "/" in line):
                                    progress(line.strip())
                            if done:
                                break
                            if time.monotonic() >= deadline:
                                raise subprocess.TimeoutExpired(command, timeout)
                            time.sleep(.5)
                code = process.wait(timeout=timeout)
            except BaseException:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=10)
                raise
        if code:
            raise RuntimeError("Blender failed (exit %s); inspect %s" % (code, output / "blender.log"))
        if sources != {p.name: file_hash(p) for p in SIMULATOR.glob("*.py")}:
            raise RuntimeError("Simulator code changed during rendering; keep this run isolated and collect after editing finishes")
        report = prepare_dataset(dataset, output / "prepared", spec, plan["seed"])
        status.update(state="complete", manifest=report["manifest"], training_allowed=report["training_allowed"])
        return report
    except BaseException as exc:
        status.update(state="failed", error=str(exc))
        raise
    finally:
        status["finished_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(output / "status.json", status)
