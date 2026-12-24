"""Mine fresh TRAIN poses from development-driving failures, never from held-out trials."""
import argparse
import json
from pathlib import Path
from PIL import Image
import numpy as np
from round4_data import assess

def classify(item,folder):
    gt=item["truth"]["geometric_points"]
    r=item["prediction"]
    with np.load(folder/(Path(item["photo"]).stem+".npz")) as data, Image.open(folder/item["photo"]) as im:
        vis,road,_=assess(im,data["semantic"],data["route"],gt)
    go=r["scores"][0]>=.6 and r["road"]>=.6
    err=[round(abs(p[0]-q[0]),2) if p is not None and v is True else None
         for p,q,v in zip(gt,r["waypoints_px"],vis)]
    why=[]
    if road is True and vis[0] is True and not go:
        why.append("missed_visible_near_or_road")
    if (road is False or vis[0] is False) and go:
        why.append("false_forward")
    if any(v is not None and v>=13. for v in err):
        why.append("coordinate_over_13px")
    if not why:
        why.append("inspect_control_and_route_coverage")
    return dict(step=item["step"],reason=why,visible=vis,road=road,point_errors_px=err,
                route_bin=r["route_bin"],center_error_m=r["cross_track_error_m"],pose=r["pose_before"])


def main():
    p=argparse.ArgumentParser()
    p.add_argument("development",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--slots",nargs="+",default=["0","1","2"])
    args=p.parse_args()
    anchors=[];cases=[]
    for f in sorted(args.development.glob("normal*/summary.json")):
        s=json.loads(f.read_text())
        if str(s["start"]) not in args.slots:
            continue
        assert s["development"]
        if s["success"]:
            continue
        traces=[classify(item,f.parent) for item in s["failure_audit"]]
        cases.append(dict(trial=f.parent.name,termination=s["termination"],samples=traces))
        for item in traces:
            if item["reason"]!=["inspect_control_and_route_coverage"]:
                anchors.append(dict(reverse=s["reverse"],pose=item["pose"],source_trial=f.parent.name,
                                    source_step=item["step"],evidence=item["reason"]))
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(anchors,indent=1))
    args.out.with_suffix(".audit.json").write_text(json.dumps(cases,indent=1))
    print("independent development anchors",len(anchors),"failed trials",len(cases))

if __name__=="__main__":
    main()
