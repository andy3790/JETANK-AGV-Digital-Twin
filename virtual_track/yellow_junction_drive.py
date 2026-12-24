# SPDX-License-Identifier: GPL-3.0-or-later
"""Run the uploaded Nano control path on Blender RGB. Scene coordinates are used only for setup and scoring."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from round4_camera import ROOT, SceneCamera, create_layout, optical_settings
from round4_drive import starts, perfect
from camera_effects import write_jpeg
from route_episode import VectorEpisode
from geometry import initial_pose_clear
from yellow_scenarios import routes, scenario, Checkpoints


def trial(a,cam,cfg,layout,seed,mode,kind,variant,reverse,worker):
    from jetank_setup import make_controller, drive_step, reference
    name="%s_%s_%s"%(kind,variant,"rev" if reverse else "fwd")
    out=a.out/name
    signature=dict(mode=mode,kind=kind,variant=variant,reverse=bool(reverse),seed=seed,split=a.split,pwm=a.pwm,
                   visible_start=not a.raw_start,model_sha256=hashlib.sha256(a.model.read_bytes()).hexdigest(),controller_hashes=a.hashes)
    if a.follow_through:signature["follow_through"]=True
    if (out/"result.json").exists():
        old=json.loads((out/"result.json").read_text())
        if old["protocol"]!=signature:raise ValueError("Existing trial settings differ")
        return
    out.mkdir(parents=True,exist_ok=True)
    initial_yaw_adjustment=0.;initial_along_adjustment=0.
    if kind=="lap":
        pose=starts(cam,variant,a.split=="dev")[reverse];targets=[]
    else:
        pose,targets=scenario(layout,kind,reverse,variant,a.split)
        if not a.raw_start:
            # Register the smallest yaw correction needed for the designated near stripe to be in view.
            # This is a setup constraint, identical for both controllers and independent of their outputs.
            nominal=dict(pose)
            found=False
            for along in (0.,-.012,-.025,-.040,.012):
                for offset in [0.]+[k*v for k in range(1,40 if kind=="tip" else 21) for v in (.04,-.04)]:
                    candidate=dict(x=nominal["x"]+along*np.cos(nominal["yaw"]),y=nominal["y"]+along*np.sin(nominal["yaw"]),yaw=nominal["yaw"]+offset)
                    pts,valid,_=perfect(cam,candidate)
                    if valid[0] and 12<=pts[0,0]<=212:
                        pose=candidate;initial_yaw_adjustment=offset;initial_along_adjustment=along;found=True;break
                if found:break
            if not found:raise ValueError("No visible starting pose in the registered window")
    assert initial_pose_clear(pose,cam.obstacles,cfg,layout["camera"])
    cam.move(pose);photo=cam.render();opt=optical_settings(seed+2923)
    rgb=cam.sensor(photo,"normal",opt,seed)
    signature_photo=hashlib.sha256(rgb.tobytes()).hexdigest()
    write_jpeg(out/"start.jpg",rgb,cfg["jpeg"]);truth=cam.truth()[0]
    if not a.raw_start and not truth["route_pixels"]:raise ValueError("No visible road at start")
    ep=VectorEpisode(dict(layout=layout,pose=pose,seed=seed,objects=[]),cfg,cam.obstacles,
                     seconds=110 if kind=="lap" else 33,dt=1/21,stall_seconds=8,bidirectional=True)
    if mode=="smooth":
        ctl=make_controller(mode,a.upload,a.upload/"centered_calibration.json",reference(a.upload))
    else:
        ctl=make_controller(mode,a.upload,a.upload/"centered_calibration.json",reference(a.upload),direction="reverse" if reverse else "forward")
    check=Checkpoints(targets);outer,branch=routes(layout);passed=False; times=[];wrong_side_frames=0
    late_errors=[];all_errors=[];min_waypoint=[];decisions={};last_pose=pose;last_cause=None;audit_count=0
    with (out/"trajectory.jsonl").open("w",encoding="utf8") as f:
        while not ep.termination:
            if ep.pose!=last_pose:
                cam.move(ep.pose);photo=cam.render();last_pose=dict(ep.pose)
            rgb=cam.sensor(photo,"normal",opt,seed+ep.steps)
            worker.stdin.write(rgb.tobytes());worker.stdin.flush()
            raw=worker.stdout.read(40)
            if len(raw)!=40:raise RuntimeError("Prediction process stopped")
            v=np.frombuffer(raw,"<f4");points=v[:6].reshape(3,2);scores=1/(1+np.exp(-np.clip(v[6:],-50,50)))
            cmd,_=drive_step(ctl,rgb[:,:,::-1],points,scores[:3],float(scores[3]),a.pwm,10+ep.time,10+ep.time-a.age)
            left,right=cmd or (0.,0.)
            evidence=getattr(ctl,"junction_stats",None)
            near_gate=evidence["used_confidence"][0] if evidence else scores[0]
            road_gate=evidence["used_road"] if evidence else scores[3]
            if not (near_gate>=.60 and road_gate>=.60) and (left or right):raise AssertionError("Visibility stop was bypassed")
            if ctl.cause=="visibility_loss" and last_cause!="visibility_loss" and audit_count<4:
                write_jpeg(out/("loss_%04d.jpg"%ep.steps),rgb,cfg["jpeg"]);audit_count+=1
            last_cause=ctl.cause
            log=ep.advance(dict(action="moving" if cmd else "stop",reason=ctl.cause,left_pwm=left,right_pwm=right))
            xy=np.array([ep.pose["x"],ep.pose["y"]]);_,eo=outer.nearest(xy);_,eb=branch.nearest(xy)
            if kind=="outer" and eo>.032 and eb+.014<eo:wrong_side_frames+=1
            if kind in ("merge","tip") and check.times:late_errors.append(eo)
            all_errors.append(eo);reason=ctl.cause;decisions[reason]=decisions.get(reason,0)+1
            log.update(points_px=points.tolist(),point_prob=scores[:3].tolist(),road_prob=float(scores[3]),control=getattr(ctl,"junction_stats",None))
            f.write(json.dumps(log,separators=(",",":"))+"\n")
            if targets and check.update(ep.pose,ep.time):
                passed=kind!="outer" or wrong_side_frames==0
                if not a.follow_through or ep.time>=14.05:
                    break
            if a.follow_through and ep.time>=14.05:
                break
        if kind=="lap":passed=ep.summary()["success"] and ep.route_direction==(-1 if reverse else 1)
    s=ep.summary()
    result=dict(protocol=signature,initial_yaw_adjustment_rad=initial_yaw_adjustment,initial_along_adjustment_m=initial_along_adjustment,start=pose,first_rgb_sha256=signature_photo,first_visible=truth["geometric_visible"],
        first_route_pixels=truth["route_pixels"],success=bool(passed) and not s["collision"],steps=ep.steps,seconds=ep.time,
        termination="checkpoints_complete" if len(check.times)==len(targets) and targets else s["termination"],
        targets=[dict(xy=p.tolist(),tangent=t.tolist(),radius=r) for p,t,r in targets],checkpoints_s=check.times,closest_m=check.closest,
        wrong_side_frames=wrong_side_frames,control=decisions,collision=s["collision"],coverage=s["route_coverage_fraction"],
        net_m=s["net_progress_m"],mean_mm=1000*np.mean(all_errors),p95_mm=1000*np.percentile(all_errors,95),
        after_merge_mean_mm=1000*np.mean(late_errors) if late_errors else None)
    temp=out/"result.tmp";temp.write_text(json.dumps(result,indent=1),encoding="utf8");temp.replace(out/"result.json")
    print(name,result["success"],result["termination"],len(check.times),wrong_side_frames,round(result["mean_mm"],1),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("upload","python","model","out"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--mode",choices=["smooth","junction"],required=True);p.add_argument("--split",choices=["dev","test","audit"],required=True)
    p.add_argument("--kinds",nargs="+",default=["outer","merge"]);p.add_argument("--variants",nargs="+",type=int,default=[0,1,2])
    p.add_argument("--directions",nargs="+",type=int,default=[0,1]);p.add_argument("--pwm",type=float,default=.77)
    p.add_argument("--follow-through",action="store_true");p.add_argument("--raw-start",action="store_true");p.add_argument("--age",type=float,default=.045)
    a=p.parse_args(sys.argv[sys.argv.index("--")+1:]);sys.path.insert(0,str(a.upload));a.out.mkdir(parents=True,exist_ok=True)
    a.hashes={name:hashlib.sha256((a.upload/name).read_bytes()).hexdigest() for name in ("jetank_setup.py","road_control.py","road_policy.zip","junction_control.py","junction_stripe.py","junction_policy.py","junction_servo.npz") if (a.upload/name).exists()}
    worker=subprocess.Popen([str(a.python),"-B",str(ROOT/"team_tools/round4_worker.py"),str(a.model)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
    try:
        for n in a.variants:
            for k in a.kinds:
                seed=((738000 if a.split=="dev" else 925000)+131*n if k=="lap" else (1918733 if a.split=="dev" else 2485177 if a.split=="audit" else 2117091)+139*n)
                cfg,layout=create_layout(seed,"printed");cam=SceneCamera(cfg,layout,seed)
                try:
                    for reverse in a.directions:trial(a,cam,cfg,layout,seed,a.mode,k,n,reverse,worker)
                finally:cam.close()
    finally:
        worker.stdin.close();worker.wait(timeout=30)
