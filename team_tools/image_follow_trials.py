"""Matched RGB-only original-mat A/B runs. Geometry is used by the renderer, teacher and scorer only."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import cv2
import numpy as np
from field_recordings import load, save, sha
from image_follow_data import OUTPUT, PRIOR, EDGE, YELLOW
from field_trials import Inference, AutoTrack, MatCamera, PathArc, trial, previous_runner, summarize, scenario, recovery_targets, Checkpoints
from yellow_scenarios import arc_for_direction


def candidate_model(folder):
    spec=load(folder/"auto_candidate.json")
    if spec.get("controller_sha256"):
        expected=sha(Path(__file__).parent/"jetson_upload/image_follow.py")
        if spec["controller_sha256"]!=expected:
            raise ValueError("Frozen controller differs from evaluation source")
    if spec.get("control_space")!="image" or sha(folder/"auto_track.onnx")!=spec["sha256"]["auto_track.onnx"]:
        raise ValueError("Image-follow candidate mismatch")
    return Inference(folder/"auto_track.onnx"),spec


def image_step(model, spec):
    # The controller receives no map, physical parameters, split, heading or starting location.
    ctl=AutoTrack(dict(control_space="image",track_probability=spec["track_probability"],**spec.get("image_steering",{})))
    def step(rgb,t,delay):
        logits,turn=model(rgb)
        logits=logits[0]
        ex=np.exp(logits-logits.max(axis=0))
        ctl.frame_mask=ex/ex.sum(axis=0)
        ctl.frame_turn=float(turn[0,0])
        return ctl.step(rgb[:,:,::-1],.39,t+delay,t)[0]
    return step,ctl


def starts(twin,k,dev,extra=False):
    road=PathArc(twin.layout["outer_points"],True)
    fraction=((.23,.46,.88) if extra else (.15,.52,.85) if dev else (.05,.40,.74))[k]
    for j in range(100):
        s=(fraction+j/100.)*road.length
        xy,d=road.at(s),road.tangent(s)
        poses={sign:dict(x=float(xy[0]),y=float(xy[1]),yaw=float(np.arctan2(sign*d[1],sign*d[0]))) for sign in (1,-1)}
        if all(np.count_nonzero(twin.render(tuple(p.values()))[1]==1)>24 for p in poses.values()):
            return poses
    raise ValueError("No visible common start")


def worker(arg):
    out,folder,kind,k,sign,version,condition,dev,overrides,extra=arg
    key="%s_%d_%s"%(kind,k,"fwd" if sign==1 else "rev")
    cv2.setNumThreads(1)
    profile=load(PRIOR)
    if condition!="nominal":
        side=condition.split("_")[0]
        profile["drive"][side+"_gain"]=.87
        profile["drive"]["time_constant_s"]=.19
    twin=MatCamera(profile)
    if kind=="lap":
        pose=starts(twin,k,dev,extra)[sign]
        target=[]
    else:
        pose,_=scenario(dict(reference_map=twin.layout),"merge",sign<0,k,"dev" if dev else "audit")
        strict=recovery_targets(twin.layout,sign)
        route=PathArc(twin.layout["outer_points"],True)
        branch=PathArc(twin.layout["branches"][-1],False)
        _,end,_=arc_for_direction(route,branch,sign)
        # Allow one chassis length for the acute join, then require the next corner in order.
        target=[(route.at(end+sign*d),route.tangent(end+sign*d)*sign,.037) for d in (.23,.33)]
        target.append(strict.targets[-1])
    original_pose = pose.copy()
    initial_rgb,initial_mask = twin.render(tuple(pose.values()))
    blind = bool(kind=="merge" and not np.any(initial_mask))
    if blind:
        # Preserve the unmodified blind stop as a separate test. Both drivers then get
        # the same visible starting pose by rotating toward the outgoing outer track.
        tangent=route.tangent(end+.04*sign)*sign
        aim=np.arctan2(tangent[1],tangent[0])
        change=(aim-pose["yaw"]+np.pi)%(2*np.pi)-np.pi
        for angle in np.arange(2.,min(180.,np.ceil(abs(np.degrees(change)))+2),2.):
            pose["yaw"]=original_pose["yaw"]+np.sign(change)*np.radians(angle)
            test_mask=twin.render(tuple(pose.values()))[1]
            if (test_mask[125:]==1).sum()>=240:
                break
        else:
            raise ValueError("Cannot find a visible S start")
    if version=="auto":
        model,spec=candidate_model(folder)
        if spec["sha256"]["field_profile.json"]!=sha(PRIOR):
            raise ValueError("Simulator and model use different appearance profiles")
        if overrides:
            spec["image_steering"]=dict(spec.get("image_steering",{}),**overrides)
        step,ctl=image_step(model,spec)
    else:
        model=Inference(EDGE/"models/road_field_fp32.onnx")
        step=previous_runner(YELLOW/"JETANK_Yellow_Outer",model,sign)
    blind_motion=None
    if blind:
        if version=="auto":
            blind_step,_=image_step(model,spec)
        else:
            blind_step=previous_runner(YELLOW/"JETANK_Yellow_Outer",model,sign)
        blind_motion=sum(bool(any(blind_step(initial_rgb,n/21,.04) or (0.,0.))) for n in range(12))
    seed=97*k+(419 if extra else 179 if dev else 33)
    first=twin.render(tuple(pose.values()))[1]
    result=trial(twin,profile,step,pose.copy(),sign,seed,kind,target)
    result.update(trial=key,version=version,condition=condition,pwm=.39,seed=seed,start_pose=list(pose.values()),
                  original_pose=list(original_pose.values()), blind_control_frames_moving=blind_motion,
                  visibility_start_yaw_adjustment_deg=float(np.degrees(pose["yaw"]-original_pose["yaw"])),
                  start_outer_px=int((first==1).sum()),start_track_px=int((first>0).sum()), image_steering=(spec.get("image_steering",{}) if version=="auto" else {}))
    if kind=="merge":
        for t,x,y,h in result["samples"]:
            strict.update(dict(x=x,y=y,yaw=h),t)
        result["strict_merge_checkpoints"]=len(strict.times)
        result["strict_merge"]=len(strict.times)==len(strict.targets)
    if version=="auto":
        result["controller_sha256"]=sha(Path(__file__).parent/"jetson_upload/image_follow.py")
        result["model_sha256"]=spec["sha256"]["auto_track.onnx"]
        result["last_observation"]=ctl.observation
        result["last_reason"]=ctl.cause
    out.mkdir(exist_ok=True,parents=True)
    save(out/(condition+"_"+version+"_"+key+".json"),result)
    return (condition,version,key,result["lap"] if kind=="lap" else result["merge_pass"],
            round(result["coverage"],3),result["wrong_branch_entries"],result["visible_stops"])


def run(args):
    overrides={k:getattr(args,k) for k in ("inner_fraction","optical_mix") if getattr(args,k) is not None}
    if overrides and not args.dev:
        raise ValueError("Final trials require frozen candidate settings")
    tasks=[(args.out,args.candidate,kind,k,sign,v,c,args.dev,overrides,args.extra) for c in args.conditions for v in args.versions
           for kind in args.kinds for k in args.slots for sign in (1,-1)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for item in pool.map(worker,tasks):
            print(*item,flush=True)


def report(folder):
    original=MatCamera(load(PRIOR))
    for condition in ("nominal","left_weak","right_weak"):
        paths=sorted(folder.glob(condition+"_*.json"))
        if not paths:
            continue
        rows=[load(p) for p in paths]
        comparison=summarize(original.layout,rows,folder/condition)
        scores={}
        for version in ("previous","auto"):
            runs=[r for r in rows if r["version"]==version]
            laps=[r for r in runs if r["trial"].startswith("lap_")]
            merges=[r for r in runs if r["trial"].startswith("merge_")]
            scores[version]=dict(laps=sum(int(r["lap"]) for r in laps),lap_trials=len(laps),
                clean_laps=sum(int(r["lap"] and not r["visible_stops"] and not r["wrong_branch_entries"]) for r in laps),
                wrong_branches=sum(r["wrong_branch_entries"] for r in laps),visible_stops=sum(r["visible_stops"] for r in laps),
                merges=sum(int(r["merge_pass"]) for r in merges),merge_trials=len(merges),
                strict_merges=sum(int(r["strict_merge"]) for r in merges))
        save(folder/condition/"summary.json",dict(scores=scores,pwm=.39,motion="simulation_priors",physical_test=False))
        print(condition,scores,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUTPUT/"simulation")
    p.add_argument("--candidate",type=Path,default=OUTPUT/"candidate")
    p.add_argument("--versions",nargs="+",choices=("auto","previous"),default=["auto","previous"])
    p.add_argument("--conditions",nargs="+",choices=("nominal","left_weak","right_weak"),default=["nominal"])
    p.add_argument("--kinds",nargs="+",choices=("lap","merge"),default=["lap","merge"])
    p.add_argument("--slots",nargs="+",type=int,choices=(0,1,2),default=[0,1,2])
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--inner-fraction",type=float)
    p.add_argument("--optical-mix",type=float)
    p.add_argument("--dev",action="store_true")
    p.add_argument("--extra",action="store_true",help="Fresh fixed start fractions and independent timing offsets")
    p.add_argument("--report",action="store_true")
    args=p.parse_args()
    report(args.out) if args.report else run(args)
