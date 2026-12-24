"""Compare road controllers on the original mat with measured camera and motor times."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from functools import lru_cache
import hashlib
import json
from zipfile import ZipFile
import os
os.environ["OMP_NUM_THREADS"]="1"
os.environ["OPENBLAS_NUM_THREADS"]="1"
import cv2
import numpy as np
from field_recordings import ROOT, load, save, sha, records, timing
from field_trials import AutoTrack, Inference, MatCamera, PathArc, trial, scenario, recovery_targets, summarize
from image_follow_trials import starts
from image_follow_data import OUTPUT, PRIOR, light
from yellow_scenarios import arc_for_direction
from mat_drive import MatDrive, row_x, descriptor


def new_control(name,out=None):
    info=load(OUTPUT/"model/auto_candidate.json")
    profile=dict(control_space="image",track_probability=info["track_probability"],**info["image_steering"])
    if name=="released_matched":profile["comparison_pwm_ceiling"]=1.
    if name not in ("released","released_matched") and out and (out/"envelope.json").is_file():
        profile["recovery_envelope"]=load(out/"envelope.json")
    return AutoTrack(profile) if name in ("released","released_matched") else MatDrive(profile)


def runner(out,name):
    folder=OUTPUT/"model" if name in ("released","released_matched","steering") else out/name
    return Inference(folder/"auto_track.onnx")


@lru_cache(maxsize=None)
def tested_identity(name, out):
    """Tie a run to its actual policy source, parameters and model. Verify the kit when present."""
    from build_mat_drive import RUNTIME, definitions
    prior = name in ("released", "released_matched")
    folder = OUTPUT / "model" if prior or name == "steering" else out / name
    weights = sha(folder / "auto_track.onnx")
    control = new_control(name, out)
    settings = dict(control.profile)
    if "recovery_envelope" in settings:
        bank = settings["recovery_envelope"]
        settings["recovery_envelope"] = {key: bank[key] for key in ("radius", "centers")}
    source = ("auto_track.py", "image_follow.py") if prior else ("auto_track.py", "image_follow.py", "mat_drive.py")
    source_files = {key: sha(RUNTIME / key) for key in source}
    policy = json.dumps([settings, source_files], sort_keys=True, separators=(",", ":")).encode()
    identity = dict(model_sha256=weights, policy_source_and_settings_sha256=hashlib.sha256(policy).hexdigest())
    package = out / "device" / (name + ".zip")
    if prior or not package.is_file():
        return identity
    with ZipFile(package) as archive:
        prefix = "JETANK_Drive/"
        spec = json.loads(archive.read(prefix + "drive.json"))
        if spec["steering"] != settings or spec["model_sha256"] != weights:
            raise ValueError("Simulation and deployment settings or weights differ")
        if archive.read(prefix + "mat_drive.py") != (RUNTIME / "mat_drive.py").read_bytes():
            raise ValueError("Simulation and deployment steering implementations differ")
        for file, names in (("auto_track.py", ("image_stripe", "trace_stripe")),
                            ("image_follow.py", ("edge_pigment", "bright_stripe", "visible_path"))):
            if definitions(RUNTIME / file, names) not in archive.read(prefix + file).decode("utf8"):
                raise ValueError("Different packaged visual tracking implementation: " + file)
        identity["controller_sha256"] = spec["controller_sha256"]
    return identity


def command(ctl, model, rgb, pwm, now, captured):
    logits,turn=model(rgb)
    score=np.exp(logits[0]-logits[0].max(axis=0))
    ctl.frame_mask=score/score.sum(axis=0)
    ctl.frame_turn=float(turn.item())
    return ctl.step(np.ascontiguousarray(rgb[:,:,::-1]),pwm,now,captured)[0]


def real_log():
    directory=OUTPUT.parent/"Road_Head_Lab/logs"
    return next(directory.glob("*60a351bb.jsonl.gz"))


def replay(out,name):
    cv2.setNumThreads(1)
    log=real_log()
    rows=records(log)
    frames,acks,pairs=timing(rows)
    ctl=new_control(name,out)
    model=runner(out,name)
    result=[]
    with ZipFile(log.parent/rows[0]["clip_file"]) as clips:
        for f in frames:
            i=f["frame"]
            im=cv2.imdecode(np.frombuffer(clips.read("frames/%08d.png"%i),np.uint8),cv2.IMREAD_COLOR)
            pair=command(ctl,model,im[:,:,::-1],f["slider_pwm"],f["control_mono_s"],f["capture_mono_s"])
            a,b=pair or (0.,0.)
            result.append(dict(frame=i,t=f["capture_mono_s"],pwm=[a,b],cause=ctl.cause,
                x=row_x(ctl.path,200.5),target=ctl.choice and ctl.choice["turn"],model=ctl.frame_turn,
                reference=f["command_pwm"],reference_cause=f["control_cause"],
                optical_turn=(ctl.choice or {}).get("optical_turn"),support=(ctl.choice or {}).get("support"),
                continued=(ctl.choice or {}).get("continued"),shape_distance=(ctl.choice or {}).get("shape_distance"),
                geometric_override=(ctl.choice or {}).get("geometric_override")))
    def excerpt(lo,hi):
        clip=result[lo-1:hi]
        return dict(left=int(sum(b["pwm"][1]-b["pwm"][0]>1e-5 for b in clip)),
                    right=int(sum(b["pwm"][0]-b["pwm"][1]>1e-5 for b in clip)),
                    right_s=sum(result[q["frame"]]["t"]-q["t"] for q in clip if q["pwm"][0]-q["pwm"][1]>1e-5),
                    median_pwm=np.median([q["pwm"] for q in clip],axis=0).tolist())
    issues={str(n):{"cause":result[n-1]["cause"],"moving":bool(any(result[n-1]["pwm"]))} for n in (148,253,342,597,689,873,922,1419)}
    summary=dict(run_id=rows[0]["run_id"],frames=len(result),signed={str(a):excerpt(a,b) for a,b in [(120,147),(665,687),(811,836),(1040,1068)]},
                 stops=issues,moving=sum(any(q["pwm"]) for q in result),
                 different_state=sum(q["cause"]!=q["reference_cause"] for q in result),
                 max_pwm_difference=max(max(abs(a-b) for a,b in zip(q["pwm"],q["reference"])) for q in result))
    save(out/"replay"/(name+".json"),dict(summary=summary,frames=result))
    print(name,summary,flush=True)


def straight_output(samples, commands, layout, pwm):
    """Score applied virtual motor outputs at straight portions of the recorded poses."""
    from field_timing import CommandTiming
    route = PathArc(layout["outer_points"], True)
    clock = CommandTiming()
    longest = continuous = peak_simultaneous = 0.
    for current, following, (delay, pair) in zip(samples, samples[1:], commands):
        progress, error = route.nearest(np.asarray(current[1:3]))
        straight = error <= .055 and np.dot(route.tangent(progress-.035), route.tangent(progress+.035)) >= .985
        clock.submit(current[0], delay, pair)
        for duration, applied in clock.advance(following[0]):
            if straight:
                peak_simultaneous = max(peak_simultaneous, min(applied))
            if straight and all(abs(v-pwm) <= .020001 for v in applied):
                continuous += duration
                longest = max(longest, continuous)
            else:
                continuous = 0.
    return dict(longest_at_requested_pwm_s=longest, peak_simultaneous_pwm=peak_simultaneous,
                straight_tolerance=.02, physical_driver=False)


def simulate(args):
    out,name,k,sign,split,condition,kind,pwm=args
    cv2.setNumThreads(1)
    profile=load(PRIOR)
    profile["timing_pairs"]=timing(records(real_log()))[2]
    if condition in ("left_weak","right_weak"):
        profile["drive"][condition.split("_")[0]+"_gain"]=.87
        profile["drive"]["time_constant_s"]=.19
    cam=MatCamera(profile)
    if split in ("independent","confirmation"):
        fractions=(.11,.58,.79) if split=="independent" else (.26,.63,.94)
        route=PathArc(cam.layout["outer_points"],True)
        for shift in range(100):
            at=(fractions[k]+shift/100.)*route.length
            point,d=route.at(at),route.tangent(at)
            poses={sg:dict(x=float(point[0]),y=float(point[1]),yaw=float(np.arctan2(sg*d[1],sg*d[0]))) for sg in (1,-1)}
            if all((cam.render(tuple(p.values()))[1]==1).sum()>24 for p in poses.values()):
                break
        else: raise ValueError("No visible independent start")
    else:
        poses=starts(cam,k,split=="dev",split=="holdout")
    pose=poses[sign]
    targets=[]
    if kind=="merge":
        route=PathArc(cam.layout["outer_points"],True)
        branch=PathArc(cam.layout["branches"][-1],False)
        pose,_=scenario(dict(reference_map=cam.layout),"merge",sign<0,k,"dev" if split=="dev" else "audit")
        _,end,_=arc_for_direction(route,branch,sign)
        targets=[(route.at(end+sign*d),route.tangent(end+sign*d)*sign,.037) for d in (.23,.33)]
        targets.append(recovery_targets(cam.layout,sign).targets[-1])
        initial=pose.copy()
        if not cam.render(tuple(pose.values()))[1].any():
            aim=route.tangent(end+.04*sign)*sign
            change=(np.arctan2(aim[1],aim[0])-pose["yaw"]+np.pi)%(2*np.pi)-np.pi
            for angle in np.arange(2.,abs(np.degrees(change))+2,2.):
                pose["yaw"]=initial["yaw"]+np.sign(change)*np.radians(angle)
                if (cam.render(tuple(pose.values()))[1][125:]==1).sum()>=240:break
    seed=97*k+{"dev":179,"nominal":33,"holdout":419,"independent":773,"confirmation":1501}[split]
    ctl=new_control(name,out)
    net=runner(out,name)
    if condition in ("shadow","glare"):
        base=cam.render
        def lit(*args,**kwargs):
            rgb,mask=base(*args,**kwargs)
            return light(rgb,condition,np.random.default_rng(seed+3937)),mask
        cam.render=lit
    elif condition=="mat_shadow":
        # The shadow is attached to the mat, so the camera travels into it and out of it.
        rng=np.random.default_rng(seed+7907)
        z=np.linspace(-.5,.5,cam.texture.shape[0],dtype=np.float32)
        a=rng.uniform(-np.pi,np.pi)
        projected=z[None,:]*np.cos(a)+z[:,None]*np.sin(a)-rng.uniform(-.2,.2)
        mix=np.clip((.13-np.abs(projected))/.055,0.,1.)
        cam.texture=np.uint8(cam.texture*(1.-.42*mix[:,:,None]))
    observations=[]
    straight_commands=[] if kind=="lap" and condition=="nominal" else None
    collect=(name=="released" and split=="dev" and kind=="lap")
    peak=[0.,0.]
    def step(rgb,t,delay):
        pair=command(ctl,net,rgb,pwm,t+delay,t)
        if straight_commands is not None:
            straight_commands.append((delay, pair or (0., 0.)))
        if pair:
            if collect:observations.append(descriptor(ctl.path,ctl.frame_turn))
            for i,value in enumerate(pair):
                peak[i]=max(peak[i],value)
        return pair
    rgb,mask=cam.render(tuple(pose.values()))
    result=trial(cam,profile,step,pose.copy(),sign,seed,kind,targets)
    if straight_commands is not None:
        result["straight_applied"] = straight_output(result["samples"], straight_commands, cam.layout, pwm)
    key="%s_%d_%s"%(kind,k,"fwd" if sign==1 else "rev")
    if collect:
        save(out/"development_geometry"/condition/(key+".json"),dict(trial=key,lap=result["lap"],wrong=result["wrong_branch_entries"],observations=observations))
    result.update(name=name,trial=key,kind=kind,condition=condition,split=split,pwm=pwm,seed=seed,start_pose=list(pose.values()),start_visible=int((mask>0).sum()),profile_pairs=len(profile["timing_pairs"]))
    result["version"] = "previous" if name in ("released", "released_matched") else "auto"
    result.update(tested_identity(name, out))
    result["observed_command_max"] = peak
    save(out/"simulation"/split/condition/name/(key+".json"),result)
    return (name,split,condition,key,result["lap"] if kind=="lap" else result["merge_pass"],round(result["coverage"],3),result["wrong_branch_entries"],result["visible_stops"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("simulate","replay"))
    p.add_argument("out",type=Path)
    p.add_argument("--names",nargs="+",default=["released","steering"])
    p.add_argument("--splits",nargs="+",choices=("dev","nominal","holdout","independent","confirmation"),default=["dev"])
    p.add_argument("--conditions",nargs="+",default=["nominal"])
    p.add_argument("--kinds",nargs="+",default=["lap"])
    p.add_argument("--pwm",type=float,default=.40)
    p.add_argument("--workers",type=int,default=4)
    args=p.parse_args()
    if args.mode=="replay":
        for name in args.names: replay(args.out,name)
    else:
        tasks=[(args.out,name,k,sig,split,cond,kind,args.pwm) for name in args.names for split in args.splits for cond in args.conditions for kind in args.kinds for k in range(3) for sig in (1,-1)]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for f in as_completed([pool.submit(simulate,t) for t in tasks]): print(*f.result(),flush=True)
