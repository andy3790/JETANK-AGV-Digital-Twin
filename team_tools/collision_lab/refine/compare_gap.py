"""Paired v6 regression tests, including physical checks of the previous stopped poses."""
import argparse
import csv
import json
from pathlib import Path
import sys
from collections import Counter

import numpy as np
from PIL import Image

from compare import read, compare_drives
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT/"virtual_track"),str(ROOT/"mobilenetv2_tools")]
import geometry
from course_control import confidence
from course_episode import CourseEpisode
from inference_worker import Predictor
from jetank_ml.motion import Trace, candidates
from jetank_ml.collision_audit import physical_sweep


def replay(baseline, model, course):
    p=baseline/course/"episode_000_on_track"
    scene=read(p/"scene.json")
    spec=model.spec
    sim=CourseEpisode(scene["frame"],read(p/"config.json"),scene["obstacles"],
                      read(p.parent/"options.json")["seconds"],.1,8.,spec)
    objects=scene["obstacles"]
    possible=[dict(object_index=i) for i in range(len(objects))]
    data=[]
    for line in (p/"trajectory.jsonl").read_text(encoding="utf8").splitlines():
        row=json.loads(line)
        command=row["command"]
        if command["action"]=="stop":
            state=sim.inference_state(spec)
            motions=candidates(spec,state)
            with Image.open(p/row["image"]) as im:
                outputs,_=model.predict(np.array(im.convert("RGB")),state)
            assert np.allclose(model.last_motions,motions)
            # Scoring only. No scene fields enter the predictor.
            old,allowed=confidence(row["outputs"][0],spec)
            new,allowed_new=confidence(outputs[0],spec)
            i=next(k for k,m in enumerate(motions) if np.isclose(m[0],.08) and m[1]==0.)
            truth=physical_sweep(row["pose_before"],objects,spec,i,possible,geometry,Trace(motions[i],spec))
            data.append(dict(course=course,step=row["step"],image=row["image"],
                             reason=command["reason"],physical=truth["status"],
                             before_clear=old[i,0],before_blocked=old[i,1],before_go=bool(allowed[i]),
                             after_clear=new[i,0],after_blocked=new[i,1],after_go=bool(allowed_new[i])))
        observed=sim.advance(command)
        assert np.allclose(list(row["pose"].values()),list(observed["pose"].values()))
    return data


def score(paths, target):
    with paths[0].open(encoding="utf8") as f, paths[1].open(encoding="utf8") as g:
        before=list(csv.DictReader(f))
        after=list(csv.DictReader(g))
    assert len(before)==len(after)>0
    rows=[]
    for a,b in zip(before,after):
        row={}
        for k in ("id","sha","scenario","motion","ego","omega","speed","turn","truth"):
            assert a[k]==b[k], (k,a[k],b[k])
            row[k]=a[k]
        for name,r in zip(("before","after"),(a,b)):
            row[name]=r["permit"]=="True"
            row[name+"_clear"]=r["clear"]
        rows.append(row)
    save_csv(target,rows)
    def summarize(subset):
        blocked=[r for r in subset if r["truth"]=="1"]
        clear=[r for r in subset if r["truth"]=="0"]
        return dict(blocked=len(blocked),clear=len(clear),images=len({r["sha"] for r in subset}),
                    miss=[sum(r[k] for r in blocked) for k in ("before","after")],
                    refused=[sum(not r[k] for r in clear) for k in ("before","after")])
    def straight(r):
        return abs(float(r["speed"])-.08)<1e-5 and float(r["turn"])==0 and float(r["omega"])==0
    report={"all":summarize(rows),"straight":summarize([r for r in rows if straight(r)])}
    for key in sorted({r["scenario"] for r in rows}):
        subset=[r for r in rows if r["scenario"]==key]
        report[key]=summarize(subset)
        report[key+"_straight"]=summarize([r for r in subset if straight(r)])
    return report


def save_csv(path,rows):
    with path.open("w",newline="",encoding="utf-8-sig") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("candidate",type=Path)
    parser.add_argument("holdout_name")
    parser.add_argument("--extra-baseline",type=Path)
    parser.add_argument("--images-only",action="store_true")
    args=parser.parse_args()
    new=args.candidate
    prior=new.parent/"clearance_02768182"
    unseen=new.parent/"unseen_02768182"/prior.name
    gates=new.parent/"gap_holdout"
    output=new/"paired"
    output.mkdir(exist_ok=True)
    results={}
    for name,left,right in (("standard",prior,new),("fresh",prior,new),("unseen",unseen,new),
                            ("passages",gates/"old",gates/args.holdout_name)):
        key="unseen" if name=="passages" else name
        results[name]=score([p/(key+".csv") for p in (left,right)],output/(name+".csv"))
        print(name,results[name]["all"])
    probes=[]
    for folder in (prior,new):
        records=read(folder/"probes.json")
        assert len(records)==86
        probes.append({k:[sum(r["new_allow"] for r in records if r["kind"]==k),
                          sum(r["kind"]==k for r in records)] for k in sorted({r["kind"] for r in records})})
    assert all((a["image"],a["hit"])==(b["image"],b["hit"])
               for a,b in zip(read(prior/"probes.json"),records))
    results["probes"]=probes
    model=Predictor(new/"study/study.onnx")
    results["stops"]={}
    raw=[]
    for k in ("gap","full91","narrow"):
        rows=replay(prior,model,k)
        raw.extend(rows)
        results["stops"][k]=dict(frames=len(rows),reasons=dict(Counter(r["reason"] for r in rows)),
            truth=dict(Counter(r["physical"] for r in rows)),
            median=[float(np.median([r[name+"_clear"] for r in rows])) for name in ("before","after")],
            accepted=[sum(r[name+"_go"] for r in rows) for name in ("before","after")])
    save_csv(output/"stops.csv",raw)
    print(results["stops"])
    if not args.images_only:
        results["drives"]=compare_drives([prior,new])
        if args.extra_baseline:
            results["drives"].update(compare_drives([args.extra_baseline,new], ("gap92","gap93")))
    (output/"comparison.json").write_text(json.dumps(results,indent=2,ensure_ascii=False),encoding="utf8")


if __name__=="__main__":
    main()
