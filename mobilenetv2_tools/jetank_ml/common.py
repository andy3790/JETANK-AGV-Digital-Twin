"""Versioned contract and JSON helpers. No torch dependency on the robot."""
import hashlib
import json
from pathlib import Path
from .motion import enabled as action_conditioned, names as candidate_names

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_NAMES = ("collision_logits", "waypoints_m", "waypoint_visible_logits", "road_visible_logit")
OUTPUT_SHAPES = ((1, 3, 3), (1, 3, 2), (1, 3), (1, 1))
PIXEL_COORDINATES = "image-uv-pixels-fixed-rows-v1"


def output_shapes(spec):
    return ((1, len(candidate_names(spec)), 3),) + OUTPUT_SHAPES[1:]


def input_shapes(spec):
    shapes = {"image": (1, 3, 224, 224)}
    if action_conditioned(spec):
        shapes["motions"] = (1, len(candidate_names(spec)), 5)
    return shapes


def pixel_waypoints(spec):
    return spec.get("coordinate_version") == PIXEL_COORDINATES


def coordinate_key(spec):
    return "waypoints_px" if pixel_waypoints(spec) else "waypoints_m"


def output_names(spec):
    return ("collision_logits", coordinate_key(spec), "waypoint_visible_logits", "road_visible_logit")


def coordinate_unit(spec):
    return "px" if pixel_waypoints(spec) else "m"


def simulator_collision_truth(spec):
    return spec.get("collision_label_source") in ("simulator-swept-geometry-v1", "simulator-swept-visible-cause-v1")


def visible_collision_cause(spec):
    return spec.get("collision_label_source") == "simulator-swept-visible-cause-v1"


def collision_training_states(spec):
    # Retain the three-logit interface. Complete simulated scenes have binary
    # truth; unknown examples must not be manufactured to satisfy a class gate.
    return ["clear", "blocked"] if simulator_collision_truth(spec) else spec["states"]


def read_json(path):
    with open(str(path), encoding="utf-8-sig") as stream:
        return json.load(stream)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_jsonl(path):
    with open(str(path), encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def file_hash(path):
    result = hashlib.sha256()
    with open(str(path), "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def contract(path=None):
    spec = read_json(path or ROOT / "configs" / "contract.json")
    return validate_contract(spec)


def validate_contract(spec):
    if spec.get("schema_version") not in ("jetank-multitask-v1", "jetank-multitask-v2"):
        raise ValueError("Unsupported model schema")
    if "motion" in spec:
        import math
        from .motion import candidates
        if not action_conditioned(spec) or spec["schema_version"] != "jetank-multitask-v2" or not pixel_waypoints(spec):
            raise ValueError("Motion inputs require the v2 pixel model contract")
        m = spec["motion"]
        if m["input_fields"] != ["speed_mps", "yaw_rate_rps", "horizon_s", "current_speed_mps", "current_yaw_rate_rps"]:
            raise ValueError("Motion field order is part of the interface")
        if len(m["normalization"]) != 5 or not all(math.isfinite(v) and v > 0 for v in m["normalization"]):
            raise ValueError("Invalid motion normalization")
        if not 1 <= len(candidate_names(spec)) <= 32 or len(set(candidate_names(spec))) != len(candidate_names(spec)):
            raise ValueError("Expected 1..32 uniquely named candidates")
        if not math.isfinite(m["time_constant_s"]) or not 0 <= m["time_constant_s"] <= 1:
            raise ValueError("Invalid nominal motion response")
        if not 0 < m["control_period_s"] <= min(a["seconds"] for a in m["candidates"]):
            raise ValueError("Control period exceeds prediction horizon")
        if not m["label_states"]:
            raise ValueError("Missing synthetic ego states")
        for key in ("max_pivot_seconds", "max_pivot_angle_rad", "reset_after_forward_m"):
            value = m.get("supervision", {}).get(key, 0)
            if not math.isfinite(value) or value <= 0:
                raise ValueError("Motion control requires bounded pivot recovery: " + key)
        if not math.isfinite(m["steering_gain_rps"]) or m["steering_gain_rps"] <= 0 or not 0 < m["pivot_min_offset"] < 1:
            raise ValueError("Invalid motion steering policy")
        if any(not math.isfinite(v) or v < 0 for v in m["score_weights"].values()):
            raise ValueError("Invalid motion score weights")
        for state in m["label_states"]:
            candidates(spec, state)
    elif spec["schema_version"] != "jetank-multitask-v1":
        raise ValueError("v2 requires explicit motion inputs")
    if spec.get("collision_label_source", "observable-sweeps-v1") not in ("observable-sweeps-v1", "simulator-swept-geometry-v1", "simulator-swept-visible-cause-v1"):
        raise ValueError("Unsupported collision label source")
    if spec["backbone"] != {"name": "mobilenet_v2", "width_mult": 1.0, "weights": "IMAGENET1K_V2", "features": [1280, 7, 7]}:
        raise ValueError("This implementation requires the plan's MobileNetV2 1.0 feature contract")
    if spec["directions"] != ["left", "straight", "right"] or spec["states"] != ["clear", "blocked", "unknown"]:
        raise ValueError("Direction/state order is part of the interface")
    if spec["input"]["width"] != 224 or spec["input"]["height"] != 224 or spec["input"]["color"] != "RGB":
        raise ValueError("Only 224x224 RGB is supported")
    if spec["input"]["resize"] != "reject_non_224" or spec["input"]["lens"] != "retain_fisheye" or spec["input"]["mirror"]:
        raise ValueError("Implement and version a new preprocessor before changing the camera geometry")
    if spec["paths"]["distance_m"] <= 0 or spec["paths"]["step_m"] <= 0:
        raise ValueError("Candidate distances must be positive")
    if visible_collision_cause(spec):
        if spec.get("collision_geometry_rule") != "physical-swept-body-v1" or not 0 < spec.get("collision_resolution_m", 0) <= .001:
            raise ValueError("Visible-cause labels require the versioned physical sweep and resolution <= 1mm")
    if pixel_waypoints(spec):
        rows = spec["waypoint_rows_px"]
        if len(rows) != 3 or not 0.5 <= rows[2] < rows[1] < rows[0] <= 223.5:
            raise ValueError("Expected three image rows ordered near to far")
        if "waypoint_distances_m" in spec or "waypoint_direction" in spec:
            raise ValueError("Pixel targets must not carry metric lookahead/direction rules")
        expected_head = "spatial-conv32-fc128-action-mlp64-v3" if action_conditioned(spec) else "spatial-conv32-fc128-pixel-rows-v2"
        if spec["heads"]["version"] != expected_head or spec["training"]["coordinate_scale_px"] != 224:
            raise ValueError("Unsupported fixed-row pixel head/loss contract")
        policy = spec["pixel_control"]
        if (len(policy["point_weights"]) != 3 or any(w <= 0 for w in policy["point_weights"])
                or not 0 < policy["turn_threshold_normalized"] < 1 or not 0 < policy["recovery_lateral_px"] < 112):
            raise ValueError("Invalid image-space steering policy")
        return spec
    if spec.get("coordinate_version") != "body-ground-x-forward-y-left-metres-v1":
        raise ValueError("Unsupported waypoint coordinate version")
    ds = spec["waypoint_distances_m"]
    if len(ds) != 3 or not 0 < ds[0] < ds[1] < ds[2]:
        raise ValueError("Expected three ordered positive lookahead distances")
    direction = spec.get("waypoint_direction", {"mode": "stored_order"})
    if direction["mode"] not in ("stored_order", "heading_aligned"):
        raise ValueError("Unsupported waypoint direction rule")
    if direction["mode"] == "heading_aligned":
        if not 0 < direction["min_heading_preference"] < 1 or not 0 < direction["probe_m"] <= ds[0]:
            raise ValueError("Invalid heading ambiguity threshold or route probe distance")
    return spec


def require_new(path):
    if Path(path).exists():
        raise ValueError("Output already exists; choose a new path: " + str(path))


def resolve_image(manifest, row):
    return (Path(manifest).resolve().parent / row["image"]).resolve()
