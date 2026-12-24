"""Offline substep audit of skipped route projection distance with the existing 99% lap rule."""
from pathlib import Path
import argparse
import json
import math
import sys
from collections import Counter
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"virtual_track"),str(ROOT/"mobilenetv2_tools")]
from geometry import load_config
from drive_model import integrate

def audit(folder):
    s=json.loads((folder/"summary.json").read_text())
    rows=[json.loads(l) for l in (folder/"trajectory.jsonl").read_text().splitlines()]
    config=load_config();route=np.asarray(s["route"],float)[:,:2]
    ab=np.roll(route,-1,axis=0)-route
    l2=(ab*ab).sum(axis=1);le=np.sqrt(l2);cs=np.r_[0.,np.cumsum(le)]
    def near(p):
        d=np.array([p["x"],p["y"]])-route
        t=np.clip(np.einsum("ij,ij->i",d,ab)/np.maximum(l2,1e-16),0,1)
        q=d-t[:,None]*ab
        ds=np.einsum("ij,ij->i",q,q);ds[l2<1e-16]=np.inf
        i=ds.argmin()
        return math.sqrt(ds[i]),cs[i]+le[i]*t[i]
    pos=s["pose"];vel=(0.,0.);er,proj=near(pos)
    length=float(cs[-1]);sign=s["route_traversal_sign"] or 1
    track=config["track"]["off_track_threshold_m"]
    counts=Counter();distance=Counter();max_pose_delta=0.;max_jump=0.;geom_progress=0.
    for r in rows:
        dur=min(1/21,r["sim_time_s"]-(r["step"]/21))
        while dur>1e-9:
            h=min(.01,dur);cmd=r["command"]
            nxt,vel=integrate(pos,vel,cmd["left_pwm"],cmd["right_pwm"],h,config["drive"])
            step=math.hypot(nxt["x"]-pos["x"],nxt["y"]-pos["y"])
            e,p=near(nxt);delta=(p-proj+length/2)%length-length/2
            if e>track or er>track:
                cause="over_centerline_error_limit"
            elif abs(delta)>3*step+.001:
                cause="nonlocal_projection_jump"
            else:
                cause="credited"
                geom_progress+=sign*delta
            counts[cause]+=1;distance[cause]+=sign*delta
            if cause=="nonlocal_projection_jump":max_jump=max(max_jump,abs(delta))
            pos,er,proj=nxt,e,p;dur-=h
        max_pose_delta=max(max_pose_delta,math.hypot(r["pose"]["x"]-pos["x"],r["pose"]["y"]-pos["y"]))
    assert max_pose_delta<.000001 and abs(geom_progress-s["net_progress_m"])<.00002,(folder,max_pose_delta,geom_progress,s["net_progress_m"])
    return dict(substeps=dict(counts),signed_projection_by_cause_m=dict(distance),
                largest_uncredited_jump_m=max_jump,replay_position_max_diff_m=max_pose_delta,
                peak_center_error_m=s["max_cross_track_error_m"],off_track_seconds=s["off_track_seconds"],
                signed_progress_m=geom_progress,route_length_m=length,coverage=s["route_coverage_fraction"],
                reasons=s["stop_and_action_reasons"])

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args()
    results={}
    for group in ("round3","round4","oracle","dev_reinforced"):
        for f in sorted((a.root/group).glob("normal*/summary.json")):
            if json.loads(f.read_text())["termination"]=="collision":
                continue
            results[group+"/"+f.parent.name]=audit(f.parent)
    a.out.write_text(json.dumps(results,indent=1))
    print(len(results),"reconstructed trajectories")
