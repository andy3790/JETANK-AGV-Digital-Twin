"""Review paired road studies and identify environments requiring fresh data."""
import argparse
import json
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def lap_pass(episode):
    return (episode["start_visible_waypoints"] > 0 and episode["laps_completed"] >= 1
            and episode["termination"] == "lap_complete" and not episode["collision"])


def classify(plan, metrics, trials):
    settings = plan["gates"]
    review = {}
    for case in plan["evaluation"]:
        key = case["id"]
        rows = metrics[case["test_group"]]
        review[key] = {}
        for stage in ("before", "after"):
            episode = trials[key][stage]
            error = rows[stage]["waypoints"]["mean_l2_px"]
            passed = lap_pass(episode)
            triggers = []
            if not passed:
                triggers.append("lap_incomplete")
            if error is None or error >= settings["mean_pixel_limit"]:
                triggers.append("pixel_error_at_or_above_limit")
            review[key][stage] = {"mean_px": error, "lap_pass": passed, "collection_triggers": triggers,
                                  "center_error_m": episode["mean_cross_track_error_m"]}
    base, new = metrics["original"]["before"], metrics["original"]["after"]
    before, after = trials["reference"]["before"], trials["reference"]["after"]

    def point_errors(result):
        result = result["waypoint_visibility"]
        return round(result["count"] * result["error_rate"])

    protection = {
        "mean_px": new["waypoints"]["mean_l2_px"] <= base["waypoints"]["mean_l2_px"] + settings["reference_mean_increase_px"],
        "p95_px": new["waypoints"]["p95_l2_px"] <= base["waypoints"]["p95_l2_px"] + settings["reference_p95_increase_px"],
        "point_errors": point_errors(new) <= point_errors(base) + settings["reference_extra_point_errors"],
        "road_errors": new["road_visibility"]["error_rate"] <= base["road_visibility"]["error_rate"],
        "lap_preserved": not lap_pass(before) or lap_pass(after),
        "coverage": after["route_coverage_fraction"] >= before["route_coverage_fraction"] - settings["reference_coverage_drop"],
    }
    return {"cases": review, "reference_protection": protection,
            "reference_protected": all(protection.values()),
            "next_collection": [key for key, stage in review.items() if stage["after"]["collection_triggers"]]}


def followup_plan(plan, review, seed):
    """Use fresh layout seeds and keep the current test sessions out of training."""
    profiles = {profile["name"]: profile for profile in plan["profiles"]}
    pending = set(review["next_collection"])
    captures = [dict(profiles.get(case["profile"], {}), name=f"followup_{case['id']}", split="train", groups=3)
                for case in plan["evaluation"] if case["id"] in pending]
    return {"seed": seed, "scenarios": plan["scenarios"], "profiles": captures,
            **{key: plan[key] for key in ("lighting", "floors")}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("--next-seed", type=int)
    args = parser.parse_args()
    plan = read(args.plan)
    metrics = read(args.run / "review/test_metrics.json")["groups"]
    trials = {case["id"]: {stage: read(args.run / "benchmark" / f"{case['id']}_{stage}" / "summary.json")["results"][0]
                           for stage in ("before", "after")} for case in plan["evaluation"]}
    report = classify(plan, metrics, trials)
    output = args.run / "gate_review.json"
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.next_seed is not None and report["next_collection"]:
        if args.next_seed == plan["seed"] or not 0 <= args.next_seed < 2147400000:
            parser.error("Choose a distinct, valid seed for new captures")
        if "appearance_catalog" in plan:
            catalog = read(args.plan.with_name(plan["appearance_catalog"]))
            for key in ("lighting", "floors"):
                plan.setdefault(key, catalog[key])
        (args.run / "next_capture_plan.json").write_text(
            json.dumps(followup_plan(plan, report, args.next_seed), indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
