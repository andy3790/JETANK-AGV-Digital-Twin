"""Review canonical automatic labels without exposing hidden simulator targets."""
import json
from pathlib import Path

from .common import action_conditioned, candidate_names, ROOT, coordinate_key, coordinate_unit, simulator_collision_truth, visible_collision_cause, read_jsonl


def gallery_payload(manifest, report, spec):
    frames = []
    for row in read_jsonl(manifest):
        labels = row["labels"]
        audit = row.get("annotation_audit", {})
        projected = labels.get("waypoints_px", audit.get("waypoint_uv_px", [None] * 3))
        # Hidden target projections are audit-only, and are not displayed as labels.
        pixels = [projected[i] if labels["waypoint_valid"][i] else None for i in range(3)]
        frames.append({"id": row["id"], "image": row["image"], "split": row["split"],
                       "scenario": row.get("scenario", ""), "motions": row.get("motions"), "labels": labels, "pixels": pixels,
                       "diagnostics": {key: audit.get(key) for key in
                                       ("waypoint_visibility_reason", "ground_coverage", "visible_obstacle_pixels", "visible_selected_route_pixels", "collision_geometry", "collision_exclusion_reason")}})
    return {"frames": frames, "splits": report["splits"], "training_allowed": report["training_allowed"],
            "blockers": report["blockers"], "states": spec["states"], "directions": candidate_names(spec), "motion": spec.get("motion"),
            "unique_images": len({r["image"] for r in frames}),
            "lookahead_m": spec.get("waypoint_distances_m"), "rows_px": spec.get("waypoint_rows_px"),
            "coordinate_key": coordinate_key(spec), "coordinate_unit": coordinate_unit(spec),
            "road_training_allowed": report.get("road_training_allowed", False),
            "simulator_collision_truth": simulator_collision_truth(spec),
            "requires_visible_collision_cause": visible_collision_cause(spec),
            "minimum_cause_pixels": spec["observability"]["min_obstacle_pixels"],
            "clear_coverage": spec["observability"]["min_ground_coverage"],
            "path_distance_m": spec["paths"]["distance_m"], "path_turn_deg": spec["paths"]["turn_deg"], "route_id": spec["route_id"],
            "waypoint_direction_mode": spec.get("waypoint_direction", {"mode": "stored_order"})["mode"]}


def write_gallery(manifest, report, spec):
    manifest = Path(manifest)
    payload = json.dumps(gallery_payload(manifest, report, spec), ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    template = (ROOT / "templates/collection_report.html").read_text(encoding="utf-8")
    output = manifest.parent / "index.html"
    output.write_text(template.replace("__COLLECTION_DATA__", payload), encoding="utf-8")
    return output.resolve()
