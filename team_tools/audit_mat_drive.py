"""Lock independent disturbances, check original S footage and off-road starts, separate from physical laps."""
import argparse
from pathlib import Path
from zipfile import ZipFile
import json
import numpy as np
import cv2
from field_trials import MatCamera,PathArc
from image_follow_data import PRIOR,OUTPUT,light,background
from field_recordings import records,load,save
from evaluate_mat_drive import runner,new_control,command,row_x
from train_mat_drive import visible_center


def audit(out,names):
    cv2.setNumThreads(1)
    nets={n:runner(out,n) for n in names}
    evidence={n:{} for n in names}
    folder=OUTPUT.parent/"Road_Head_Lab/logs"
    source=next(folder.glob("*90be1c8f.jsonl.gz"))
    old=records(source)
    frames={r["frame"]:r for r in old if r["kind"]=="frame"}
    marks=load(OUTPUT/"evaluation/historical_incident.json")
    intervals={r["frame"]:r["interval"] for r in marks["frames"]}
    ctls={n:new_control(n,out) for n in names}
    rows=[]
    with ZipFile(folder/old[0]["clip_file"]) as z:
        for path in sorted(p for p in z.namelist() if p.startswith("frames/") and p.endswith(".png")):
            i=int(Path(path).stem)
            if i not in frames:continue
            f=frames[i]
            rgb=cv2.imdecode(np.frombuffer(z.read(path),np.uint8),cv2.IMREAD_COLOR)[:,:,::-1]
            item={"frame":i}
            for n,model in nets.items():
                ctl=ctls[n]
                pair=command(ctl,model,rgb,.4,f["control_mono_s"],f["capture_mono_s"])
                if i in intervals:
                    x=row_x(ctl.path,200.5)
                    item[n]=dict(x=x,inside=bool(x is not None and intervals[i][0]<=x<=intervals[i][1]),moving=bool(pair and any(pair)))
            if i in intervals:rows.append(item)
    for n in names:evidence[n]["S"]={"inside":sum(r[n]["inside"] for r in rows),"scored":len(rows)}

    base=OUTPUT/"dataset"
    data=load(base/"dataset.json")["rows"]
    pp=[];neg={k:[] for k in ("print","shadow","blank","carpet")}
    for q in data:
        if q["split"]!="test":continue
        if q.get("negative") in neg:neg[q["negative"]].append(q)
        elif q["source"]=="mat" and q["condition"]=="normal" and q["frame"]%3==0:
            mask=cv2.imread(str(base/q["mask"]),0)==1
            if mask[90:].sum()>600 and min(mask[140].sum(),mask[200].sum())>=4:pp.append(q)
    for name,net in nets.items():
        cases=[]
        for j in range(10):
            good,bad=[cv2.imread(str(base/v["image"]))[:,:,::-1] for v in (pp[j],neg[("print","shadow","blank","carpet")[j%4]][j])]
            ctl=new_control(name,out); moves=[]
            for i,rgb in enumerate([bad]*5+[good]*6+[bad]*4+[good]*6):
                t=1+i/21
                moves.append(bool(command(ctl,net,rgb,.40,t+.038,t)))
            cases.append(dict(false_start=any(moves[:5]),started=moves[7],first_loss=not moves[11],false_go=any(moves[11:15]),restart=next((i/21 for i,m in enumerate(moves[15:]) if m),None)))
        evidence[name]["placement"]=cases
        audits=[]
        for category in ("release_print","final_print"):
            q=load(OUTPUT/category/"audit.json")
            fail=visible=0
            errors=[]
            for case in q["cases"]:
                rgb=cv2.imread(str(OUTPUT/category/case["image"]))[:,:,::-1];ctl=new_control(name,out)
                for t in (1.,1.07,1.14):pair=command(ctl,net,rgb,.4,t+.03,t)
                expected = case["group"] != "colored_floor"
                moved = bool(pair)
                if expected:
                    visible += int(moved)
                else:
                    fail += int(moved)
                if expected != moved:
                    errors.append(dict(image=case["image"], group=case["group"],
                                       cause=ctl.cause, path=ctl.path, support=ctl.observation.get("support") if ctl.observation else None))
            audits.append(dict(seed=q["seed"],counts=q["samples"],false_start=fail,visible_start=visible,errors=errors))
        evidence[name]["printed_floors"]=audits
    cam=MatCamera(load(PRIOR));route=PathArc(cam.layout["outer_points"],True)
    outcomes={n:{"opposite_s":0.,"labelled_s":0.,"held_s":0.,"visible_errors":[],"visible_misses":0} for n in names}
    for j in range(48):
        rng=np.random.default_rng(381101+j)
        side=rng.choice([-1,1]);progress=rng.uniform(0,route.length);lateral=rng.uniform(-.064,.064);rotation=rng.uniform(-.6,.6)
        ctls={n:new_control(n,out) for n in names}
        for i in range(16):
            at=progress+side*.0035*i
            tangent=side*route.tangent(at,.025);p=route.at(at)+lateral*np.array([-tangent[1],tangent[0]])
            angle=np.arctan2(tangent[1],tangent[0])+rotation
            rgb,mask=cam.render((*p,angle))
            if j%4: rgb=light(rgb,("normal","glare","shadow","combined")[j%4],np.random.default_rng(381101+j))
            near=visible_center(mask,rgb,200,None)
            mid=None if near is None else visible_center(mask,rgb,150,near)
            ahead=route.at(at+side*.18)-p
            lateral_target=-np.sin(angle)*ahead[0]+np.cos(angle)*ahead[1]
            opt=None if mid is None else .8*(112-near)/112.+(near-mid)/50
            labelled=i>=3 and opt is not None and abs(opt)>.22 and abs(lateral_target)>.018 and opt*lateral_target>0
            for name,model in nets.items():
                ctl=ctls[name];t=.075*i+1
                pair=command(ctl,model,rgb,.4,t+.085,t)
                o=outcomes[name]
                if near is not None:
                    px=row_x(ctl.path,200.)
                    if px is None:o["visible_misses"]+=1
                    else:o["visible_errors"].append(abs(px-near))
                if labelled:
                    o["labelled_s"]+=.075
                    if not pair:o["held_s"]+=.075
                    elif (pair[1]-pair[0])*np.sign(lateral_target)<-.005:o["opposite_s"]+=.075
    for n,v in outcomes.items():
        errors=v.pop("visible_errors")
        v.update(visible_scored=len(errors),visible_mean_px=float(np.mean(errors)) if errors else None)
        evidence[n]["locked_curves"]=v
    save(out/"independent_audit.json",dict(real_S=rows,candidates=evidence,locked_seed_start=381101))
    print(evidence,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("out",type=Path)
    p.add_argument("--names",nargs="+",default=["released","steering","student","ensemble"])
    a=p.parse_args();audit(a.out,a.names)
