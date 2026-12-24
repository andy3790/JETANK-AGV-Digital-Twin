# SPDX-License-Identifier: GPL-3.0-or-later
"""Matched field-PWM closed loops. Only the diagnostic oracle receives route coordinates."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from round4_camera import ROOT, SPEC, SceneCamera, create_layout, optical_settings
from camera_effects import write_jpeg
from collect_road import camera_transform
from geometry import initial_pose_clear, tangent
from jetank_ml.camera import project
from jetank_ml.pixel_targets import row_targets
from route_episode import VectorEpisode


def starts(cam,slot,dev,centered=False):
    path=cam.layout["points"]
    fraction=([.16,.53,.86] if dev else [.05,.40,.74])[slot]
    for offset in range(len(path)):
        i=(int(len(path)*fraction)+offset)%len(path)
        starts=[]
        for sign in (0,1):
            pose=dict(x=path[i][0],y=path[i][1],yaw=tangent(path,i)+sign*math.pi)
            if not initial_pose_clear(pose,cam.obstacles,cam.config,cam.layout["camera"]):
                break
            cam.move(pose)
            truth=cam.truth()[0]
            if not truth["geometric_visible"][0] or (centered and not 30<=truth["geometric_points"][0][0]<=194):
                break
            starts.append(pose)
        if len(starts)==2:
            return starts
    raise ValueError("No mutually visible starting pose")


def perfect(cam,pose):
    tf=camera_transform(pose,cam.layout["camera"])
    ps=row_targets(cam.layout["points"],cam.model,tf,SPEC["waypoint_rows_px"])
    vis=np.array([p is not None for p in ps],float)
    xy=np.array([[112.,y] if p is None else [float(project([p],cam.model,tf)[0][0,0]),y]
                 for p,y in zip(ps,SPEC["waypoint_rows_px"])])
    return xy,vis,float(any(vis))


def run(args,cond,slot,reverse,worker,controller):
    dev=args.dev
    name=cond+f"_{slot}_"+("rev" if reverse else "fwd")
    out=args.out/name
    out.mkdir(parents=True,exist_ok=True)
    file=out/"summary.json"
    if file.is_file():
        done=json.loads(file.read_text(encoding="utf8"))
        expected=(cond,slot,bool(reverse),dev,args.oracle,"FieldController("+args.controller+")")
        recorded=tuple(done[k] for k in ("condition","start","reverse","development","oracle","controller"))
        if recorded != expected or (done.get("model_sha256") is not None and done["model_sha256"]!=args.model_hash):
            raise ValueError("Existing trial used a different condition, controller or model")
        if done.get("teaching_map_sha256")!=args.teaching_hash:raise ValueError("Different teaching map")
        if args.controller!="smooth" and (done.get("lookahead_m")!=args.lookahead or done.get("curve_scale")!=args.curve_scale or
                done.get("edge_band",args.edge_band)!=args.edge_band or done.get("entry_margin_m",args.entry_margin)!=args.entry_margin or done.get("edge_lead_s",0.)!=args.edge_lead_s or done.get("corner_timing")!=args.corner_timing):
            raise ValueError("Existing trial used different centered steering parameters")
        return
    seed=(738000 if dev else 925000)+slot*131
    surface=cond if cond.startswith("dark_") else "printed"
    config,layout=create_layout(seed,surface,["purple","charcoal","navy"][slot],slot%2==1)
    cam=SceneCamera(config,layout,seed)
    optics=optical_settings(seed+2923)
    pose=starts(cam,slot,dev,centered=surface=="dark_reference" and slot==1)[reverse]
    cam.move(pose)
    case=cond if surface=="printed" else "normal"
    first_rgb=cam.sensor(cam.render(),case,optics,seed)
    write_jpeg(out/"start.jpg",first_rgb,config["jpeg"])
    meta,sem,depth,route=cam.truth()
    frame=dict(layout=layout,pose=pose,seed=seed,objects=[])
    ep=VectorEpisode(frame,config,cam.obstacles,seconds=110,dt=1/21,stall_seconds=8,bidirectional=True)
    if args.controller=="smooth":
        ctl=controller("smooth")
    else:
        model=dict(cam.model, body_from_camera_opencv=camera_transform(dict(x=0.,y=0.,yaw=0.),layout["camera"]).tolist(),
                   ground_z_m=.003)
        ctl=controller(args.controller,{"camera":model,"drive":config["drive"],"edge_band":args.edge_band,"entry_margin":args.entry_margin,"edge_lead_s":args.edge_lead_s,"corner_timing":args.corner_timing,"teaching_map":args.teaching_map},args.lookahead,args.curve_scale)
    traces=[]
    cache_pose=None
    try:
        with (out/"trajectory.jsonl").open("w",encoding="utf8") as f:
            while not ep.termination:
                pose=dict(ep.pose)
                if cache_pose!=pose:
                    cam.move(pose)
                    if not args.oracle:
                        clean=cam.render()
                    cache_pose=pose
                t=time.perf_counter()
                if args.oracle:
                    pts,scores,road=perfect(cam,pose)
                else:
                    rgb=cam.sensor(clean,case,optics,seed+ep.steps)
                    worker.stdin.write(rgb.tobytes());worker.stdin.flush()
                    raw=worker.stdout.read(40)
                    if len(raw)!=40:
                        raise RuntimeError("Inference worker exited")
                    v=np.frombuffer(raw,"<f4")
                    pts=v[:6].reshape(3,2)
                    probs=1/(1+np.exp(-np.clip(v[6:],-50,50)))
                    scores,road=probs[:3],float(probs[3])
                dt_ms=(time.perf_counter()-t)*1000
                if args.controller=="taught":
                    pwm,reason=ctl.step(pts,scores,road,.39,10+ep.time,10+ep.time-.032,rgb=rgb)
                else:
                    pwm,reason=ctl.step(pts,scores,road,.39,10+ep.time,10+ep.time-.032)
                command=dict(action=reason if pwm else "stop",reason=ctl.cause,
                             left_pwm=float(pwm[0]) if pwm else 0.,right_pwm=float(pwm[1]) if pwm else 0.)
                rec=ep.advance(command,dt_ms)
                near=ep.nearest()
                rec.update(waypoints_px=pts.tolist(),scores=scores.tolist(),road=road,
                           route_bin=int(ep.route_position(near)/ep.route_length*512)%512)
                if args.controller!="smooth":
                    rec["controller_decision"]=ctl.policy.choice
                    rec["target_pwm"]=ctl.target
                traces.append(rec)
                f.write(json.dumps(rec,separators=(",",":"))+"\n")
        summary=dict(ep.summary(),condition=cond,start=slot,reverse=bool(reverse),seed=seed,
                     pose=frame["pose"],start_geometric=meta,controller="FieldController("+args.controller+")",lookahead_m=args.lookahead,curve_scale=args.curve_scale,
                     model_sha256=args.model_hash,teaching_map_sha256=args.teaching_hash,edge_band=args.edge_band,entry_margin_m=args.entry_margin,edge_lead_s=args.edge_lead_s,corner_timing=args.corner_timing,
                     fixed_pwm=.39,frequency_hz=21,threshold=.60,development=dev,oracle=args.oracle,
                     route=layout["points"],optics=optics,
                     center_p95_m=float(np.percentile([r["cross_track_error_m"] for r in traces],95)) if traces else None)
        if traces and not ep.summary()["success"]:
            # Audit approach, highest deviation and final pose; never supplied to the learned policy.
            inds=sorted(set([max(0,len(traces)-190),max(0,len(traces)-169),
                             int(np.argmax([r["cross_track_error_m"] for r in traces])),len(traces)-1]))
            audit=[]
            for idx in inds:
                rec=traces[idx];cam.move(rec["pose_before"])
                gt,sem,dep,mask=cam.truth()
                rgb=cam.sensor(cam.render(),case,optics,seed+idx)
                file=f"audit_{idx}.jpg"
                write_jpeg(out/file,rgb,config["jpeg"])
                np.savez_compressed(out/f"audit_{idx}.npz",semantic=sem,route=mask)
                audit.append(dict(step=idx,truth=gt,prediction=rec,photo=file))
            summary["failure_audit"]=audit
        tmp=out/"summary.tmp"
        tmp.write_text(json.dumps(summary,separators=(",",":")),encoding="utf8")
        tmp.replace(out/"summary.json")
        print(name,summary["termination"],round(summary["completion_fraction"],3),len(traces),flush=True)
    finally:
        cam.close()


def main():
    p=argparse.ArgumentParser()
    for key in ("lab","python","out"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--model",type=Path);p.add_argument("--oracle",action="store_true")
    p.add_argument("--edge-band",nargs=2,type=float,default=[.93,.988])
    p.add_argument("--teaching-map",type=Path)
    p.add_argument("--corner-profile",type=Path)
    p.add_argument("--edge-lead-s",type=float,default=0.)
    p.add_argument("--entry-margin",type=float,default=.020)
    p.add_argument("--controller",choices=["smooth","ground","centered","taught"],default="smooth")
    p.add_argument("--lookahead",type=float,default=.10)
    p.add_argument("--curve-scale",type=float,default=.70)
    p.add_argument("--dev",action="store_true")
    p.add_argument("--slots",nargs="+",type=int,default=[0,1,2])
    p.add_argument("--conditions",nargs="+",default=["normal","glare","shadow","combined","dark_reference","dark_cycle"])
    args=p.parse_args(sys.argv[sys.argv.index("--")+1:])
    args.corner_timing=json.loads(args.corner_profile.read_text(encoding="utf8")) if args.corner_profile else None
    if args.controller=="taught" and (args.oracle or not args.teaching_map):
        raise ValueError("Taught corners require live RGB and the training map")
    args.teaching_hash=hashlib.sha256(args.teaching_map.read_bytes()).hexdigest() if args.teaching_map else None
    sys.path.insert(0,str(args.lab))
    from road_control import FieldController
    args.out.mkdir(parents=True,exist_ok=True)
    args.model_hash=None if args.oracle else hashlib.sha256(args.model.read_bytes()).hexdigest()
    worker=None
    if not args.oracle:
        worker=subprocess.Popen([str(args.python),"-B",str(ROOT/"team_tools/round4_worker.py"),str(args.model)],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
    try:
        for cond in args.conditions:
            for slot in args.slots:
                for reverse in (0,1):
                    run(args,cond,slot,reverse,worker,FieldController)
    finally:
        if worker:
            worker.stdin.close()
            worker.wait(timeout=30)


if __name__=="__main__":
    main()
