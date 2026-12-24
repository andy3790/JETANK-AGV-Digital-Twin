"""Compare all registered RGB episodes and their paired chassis errors on the original mat."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from center_compare import by_section, draw_maps, matched, read, route_errors, score, trace


def group_summary(metrics):
    return dict(
        laps=sum(r["passed"] for r in metrics),
        trials=len(metrics),
        mean_coverage_pct=float(np.mean([r["coverage_pct"] for r in metrics])),
        mean_error_mm=float(np.mean([r["center_mean_mm"] for r in metrics])),
        mean_trial_p95_mm=float(np.mean([r["center_p95_mm"] for r in metrics])),
        worst_trial_p95_mm=max(r["center_p95_mm"] for r in metrics),
        within_10_20_mm=sum(r["passed"] and r["center_mean_mm"]<=10 and r["center_p95_mm"]<=20 for r in metrics),
        lap_times_s=[r["lap_s"] for r in metrics if r["passed"]],
    )


def main(args):
    args.out.mkdir(parents=True,exist_ok=True)
    cases={};plots={}
    folders={"smooth":"baseline","head_only":"same_head_old","final":"final"}
    refs={"early":"guarded","prior_head":"retrained"}
    same=("pose","route","seed","optics","threshold","frequency_hz","fixed_pwm","development","condition","evaluation_version")
    with ZipFile(args.previous) as old:
        for slot in range(3):
            for rev in (False,True):
                case="normal_%d_%s"%(slot,"rev" if rev else "fwd")
                root=args.drive/"baseline"/case
                ref=read(root/"summary.json")
                first=(root/"start.jpg").read_bytes()
                assert ref["fixed_pwm"]==.39 and ref["threshold"]==.60 and ref["frequency_hz"]==21
                assert not ref["development"] and ref["start_geometric"]["geometric_visible"][0]
                scores={};bins={};tracks={};sections={};joined={}
                for key in list(folders)+list(refs):
                    if key in folders:
                        d=args.drive/folders[key]/case
                        s=read(d/"summary.json");rgb=(d/"start.jpg").read_bytes()
                        rows=trace((d/"trajectory.jsonl").read_text(encoding="utf8"))
                    else:
                        prefix="drive/"+refs[key]+"/"+case+"/"
                        s=json.loads(old.read(prefix+"summary.json"));rgb=old.read(prefix+"start.jpg")
                        rows=trace(old.read(prefix+"trajectory.jsonl"))
                    assert all(s[k]==ref[k] for k in same) and not s["oracle"] and rgb==first
                    assert s["success"]==bool(s["net_progress_m"]>=s["route_length_m"] and s["route_coverage_fraction"]>=.99 and not s["collision"])
                    if s["success"]:assert s["route_traversal_sign"]==(-1 if rev else 1)
                    assert not any(r["command"]["reason"]=="visibility_loss" and (r["command"]["left_pwm"] or r["command"]["right_pwm"]) for r in rows)
                    bins[key]=route_errors(rows);tracks[key]=rows
                    metrics=score(s)
                    metrics.update(laps_completed=s["laps_completed"],net_progress_m=s["net_progress_m"],
                        min_near_start=float(rows[0]["scores"][0]),first_near_x=float(rows[0]["waypoints_px"][0][0]),
                        collision=s["collision"],distinct_stop_events=sum(r["command"]["reason"]=="visibility_loss" and (i==0 or rows[i-1]["command"]["reason"]!="visibility_loss") for i,r in enumerate(rows)))
                    scores[key]=metrics
                    sections[key]=by_section(rows,ref["route"],rev)
                for k in ("smooth","head_only","early","prior_head"):
                    joined[k]=matched(bins[k],bins["final"])
                cases[case]=dict(start=slot+1,reverse=rev,seed=ref["seed"],start_image_sha256=hashlib.sha256(first).hexdigest(),
                    actual_near_start_px=ref["start_geometric"]["geometric_points"][0][0],metrics=scores,paired_with_final=joined,sections=sections)
                plots[case]=(ref,tracks,scores)
    groups={k:group_summary([t["metrics"][k] for t in cases.values()]) for k in scores}
    for k in ("smooth","head_only","early","prior_head"):
        shared=[t["paired_with_final"][k] for t in cases.values()]
        groups[k]["paired"]={v:np.mean([x[v] for x in shared],axis=0).tolist() for v in ("first","second")}
        groups[k]["paired"]["bins"]=[x["bins"] for x in shared]
    draw_maps(plots,"final","보강 모델 · 개선 조향",args.out/"original_mat_trajectories.png")
    (args.out/"comparison.json").write_text(json.dumps(dict(aggregate=groups,trials=cases),indent=1),encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("drive","previous","out"):p.add_argument(k,type=Path)
    main(p.parse_args())
