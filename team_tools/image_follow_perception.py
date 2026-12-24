"""Score image decisions separately from path positions and exercise loss and replacement sequences."""
import argparse
from pathlib import Path
import cv2
import numpy as np
from image_follow_trials import candidate_model, image_step, Inference
from image_follow_data import OUTPUT, EDGE, YELLOW, HOME
from field_recordings import load,save,sha
from field_incident import compare
from image_follow import visible_path


def probability(model, rgb):
    logits,turn=model(rgb)
    p=np.exp(logits[0]-logits[0].max(axis=0))
    return p/p.sum(axis=0),float(turn[0,0])


def row_center(path,y):
    if not path:
        return None
    xy=np.array(sorted(path,key=lambda p:p[1]))
    if xy[0,1]<=y<=xy[-1,1]:
        return float(np.interp(y,xy[:,1],xy[:,0]))
    return None


def perception(root,candidate,split,thresholds):
    import json
    old={r["id"]:r for r in map(json.loads,(EDGE/"data/manifest.jsonl").read_text(encoding="utf8").splitlines())}
    data=[r for r in load(root/"dataset.json")["rows"] if r["split"]==split]
    model,spec=candidate_model(candidate)
    results={t:dict(images=0,absent=0,false_visible=0,visible=0,miss=0,points=0,errors=[],by_origin={}) for t in thresholds}
    for row in data:
        bgr=cv2.imread(str(root/row["image"]))
        mask=cv2.imread(str(root/row["mask"]),cv2.IMREAD_GRAYSCALE)
        prob,turn=probability(model,bgr[:,:,::-1])
        # Visible refers to a stripe physically visible in the lower/reachable image.
        present=(mask>0)&(mask!=255)
        reachable=bool((present[76:]).sum()>=55 and present[86:].any())
        absent=not present.any()
        target=[]
        if row["source"]=="edge":
            ls=old[row["source_id"]]["labels"]
            target=[point for point,vis,valid in zip(ls["waypoints_px"],ls["waypoint_visible"],ls["waypoint_valid"]) if vis and valid and point is not None]
        else:
            for y in (200.5,140.5,80.5):
                xs=np.flatnonzero(mask[int(y)]==1)
                if 2<=len(xs) and xs[0]>0 and xs[-1]<223 and np.all(np.diff(xs)==1):
                    target.append(((xs[0]+xs[-1])/2,y))
        for thresh,s in results.items():
            path,_=visible_path(bgr,prob,[],thresh,spec.get("image_steering",{}).get("pigment_model"))
            s["images"]+=1
            s["absent"]+=int(absent)
            s["visible"]+=int(reachable)
            s["false_visible"]+=int(absent and bool(path))
            if absent and path:
                from auto_track import AutoTrack
                ctrl=AutoTrack(dict(control_space="image",track_probability=thresh,**spec.get("image_steering",{})))
                ctrl.frame_mask,ctrl.frame_turn=prob,turn
                for t in (1.,1.05,1.10):
                    command,_=ctrl.step(bgr,.39,t+.04,t)
                s.setdefault("absent_detections",[]).append(dict(image=row["image"],third_pwm=command,reason=ctrl.cause))
            s["miss"]+=int(reachable and not path)
            class_id=row.get("negative") or row["source"]
            g=s["by_origin"].setdefault(class_id,[0,0,0,0])
            for j,v in enumerate((absent,absent and bool(path),reachable,reachable and not path)):
                g[j]+=int(v)
            s["points"]+=len(target)
            for tx,y in target:
                x=row_center(path,y)
                if x is not None:
                    s["errors"].append(abs(tx-x))
    for s in results.values():
        e=s.pop("errors")
        s["scored_points"]=len(e)
        s["mean_px"]=float(np.mean(e)) if e else None
        s["p95_px"]=float(np.percentile(e,95)) if e else None
    return results


def fixed_test(candidate):
    import json
    root=HOME/"JETANK_Test_2026-11-18/test_data"
    rows={}
    for line in (root/"dataset.jsonl").read_text(encoding="utf8").splitlines():
        row=json.loads(line)
        if row["split"]=="test":
            rows.setdefault(row["image_sha256"],row)
    model,spec=candidate_model(candidate)
    old=Inference(EDGE/"models/road_field_fp32.onnx")
    measurements={}
    for row in rows.values():
        bgr=cv2.imread(str(root/row["image"]))
        rgb=bgr[:,:,::-1]
        prob,_=probability(model,rgb)
        path,_=visible_path(bgr,prob,[],spec["track_probability"],spec.get("image_steering",{}).get("pigment_model"))
        old_xy=old(rgb)[0][0]
        labels=row["labels"]
        for group in ("all",row.get("environment_profile") or "original"):
            m=measurements.setdefault(group,dict(images=0,old=[],new=[],paired_old=[]))
            m["images"]+=1
            for j,(point,valid,vis) in enumerate(zip(labels["waypoints_px"],labels["waypoint_valid"],labels["waypoint_visible"])):
                if not (point is not None and valid and vis):
                    continue
                x,y=point
                err=abs(float(old_xy[j,0])-x)
                m["old"].append(err)
                xp=row_center(path,y)
                if xp is not None:
                    m["new"].append(abs(xp-x))
                    m["paired_old"].append(err)
    return {k:dict(images=v["images"],visible_points=len(v["old"]),reported_points=len(v["new"]),
            old_all_px=float(np.mean(v["old"])) if v["old"] else None,
            old_paired_px=float(np.mean(v["paired_old"])) if v["paired_old"] else None,
            candidate_px=float(np.mean(v["new"])) if v["new"] else None) for k,v in measurements.items()}


def replacement(root,candidate):
    model,spec=candidate_model(candidate)
    test=[r for r in load(root/"dataset.json")["rows"] if r["split"]=="test"]
    pos=[]
    neg={k:[] for k in ("blank","shadow","print","carpet")}
    for r in test:
        name=r.get("negative")
        if name in neg:
            neg[name].append(r)
        elif r["source"]=="mat" and r["condition"]=="normal" and not r["frame"]%3:
            ink=cv2.imread(str(root/r["mask"]),cv2.IMREAD_GRAYSCALE)==1
            if ink[90:].sum()>600 and all(ink[y].sum()>=4 for y in (140,200)):
                pos.append(r)
    cases=[]
    for i in range(10):
        style=("print","shadow","blank","carpet")[i%4]
        negative=neg[style][i]
        p=pos[i]
        good,bad=[cv2.imread(str(root/r["image"]))[:,:,::-1] for r in (p,negative)]
        step,ctl=image_step(model,spec)
        seq=[bad]*5+[good]*6+[bad]*4+[good]*6
        moves=[]
        for j,rgb in enumerate(seq):
            command=step(rgb,j/21,.038)
            moves.append(bool(command and any(command)))
        cases.append(dict(positive=p["image"],negative=negative["image"],kind=style,moving=moves,
            false_start=any(moves[:5]),started=moves[7],first_loss_zero=not moves[11],any_absent_go=any(moves[11:15]),
            replaced_within_s=next(((j+1)/21 for j,v in enumerate(moves[15:]) if v),None)))
    return cases


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split",choices=("val","test"),required=True)
    p.add_argument("--thresholds",nargs="+",type=float)
    p.add_argument("--select",action="store_true",help="Choose the candidate threshold from validation only")
    p.add_argument("--candidate",type=Path,default=OUTPUT/"candidate")
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    cv2.setNumThreads(1)
    thresholds=a.thresholds or [load(a.candidate/"auto_candidate.json")["track_probability"]]
    if a.select and a.split!="val":
        raise ValueError("Thresholds can only be selected on validation data")
    result=perception(OUTPUT/"dataset",a.candidate,a.split,thresholds)
    save(a.out/"perception.json",result)
    print(result,flush=True)
    if a.select:
        selected=min(result,key=lambda t:(result[t]["false_visible"],result[t]["miss"],result[t]["mean_px"] or 0))
        info=load(a.candidate/"auto_candidate.json")
        info.update(track_probability=selected,threshold_validation_sha256=sha(a.out/"perception.json"))
        save(a.candidate/"auto_candidate.json",info)
        print("selected",selected,flush=True)
    if a.split=="test":
        final=next(iter(result.values()))
        absent=final.get("absent_detections",[])
        save(a.out/"negative_audit.json",dict(full_no_track_frames=final["absent"],repeated_static_false_starts=sum(bool(x["third_pwm"]) for x in absent),episodes=absent))
        save(a.out/"replacement.json",replacement(OUTPUT/"dataset",a.candidate))
        save(a.out/"fixed_218.json",fixed_test(a.candidate))
        compare(a.candidate,HOME/"Road_Head_Lab/logs",YELLOW/"reports/actual_outer_annotation.json",a.out/"historical_incident.json")
