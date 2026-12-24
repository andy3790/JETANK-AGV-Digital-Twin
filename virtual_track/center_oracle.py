"""Matched ideal-image development trials and centerline visibility diagnostics; no renderer is required."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"virtual_track"),str(ROOT/"mobilenetv2_tools")]
from jetank_ml.camera import project
from jetank_ml.pixel_targets import row_targets
from route_episode import VectorEpisode
from geometry import tangent

ROWS=np.array([200.5,140.5,80.5])


class OracleImageRows:
    """The canonical continuous-branch row labeling with cached 1mm path samples and batched crossings."""
    def __init__(self,scene):
        self.model=scene["model"]
        self.extrinsics=np.array(self.model["body_from_camera_opencv"])
        self.route=np.array(scene["route"])
        dense=[]
        for a,b in zip(self.route,np.roll(self.route,-1,axis=0)):
            n=max(1,int(np.ceil(np.linalg.norm(b-a)/.001)))
            dense.extend(a+(b-a)*np.arange(n)[:,None]/n)
        self.xyz=np.column_stack((dense,np.full(len(dense),.003)))

    def transform(self,pose):
        a=pose["yaw"];c,s=math.cos(a),math.sin(a)
        body=np.array([[c,-s,0,pose["x"]],[s,c,0,pose["y"]],[0,0,1,0],[0,0,0,1]])
        return body@self.extrinsics

    def observe(self,pose):
        tf=self.transform(pose)
        uv,inside,_=project(self.xyz,self.model,tf)
        n=len(uv)
        y=uv[:,1];yn=np.roll(y,-1)
        slots,idx=np.where((y[None,:]<=ROWS[:,None])!=(yn[None,:]<=ROWS[:,None]))
        xy=np.column_stack((np.full(3,112.),ROWS));vis=np.zeros(3,bool)
        if not len(idx):return xy,vis.astype(float),0.
        direction=np.where(yn[idx]>y[idx],-1,1)
        a=self.xyz[idx];d=self.xyz[(idx+1)%n]-a
        t=np.clip((ROWS[slots]-y[idx])/(yn[idx]-y[idx]),0,1)
        # Refine directly on the projected segment. At the lens seam the canonical
        # residual/in-frame checks discard the spurious wrapped intersection.
        for _ in range(2):
            uv0,ok,_=project(a+t[:,None]*d,self.model,tf)
            t=np.clip(t+(ROWS[slots]-uv0[:,1])/(yn[idx]-y[idx]),0,1)
        up,ok,_=project(a+t[:,None]*d,self.model,tf)
        ok &= np.abs(up[:,1]-ROWS[slots])<.01
        loc=idx+t
        for first in range(3):
            where=np.flatnonzero(ok & (slots==first))
            if len(where):break
        else:return xy,vis.astype(float),0.
        seed=min(where,key=lambda j:(abs(up[j,0]-112.),up[j,0]))
        xy[first,0]=up[seed,0];vis[first]=True
        step=(np.arange(n)-loc[seed])*direction[seed]%n
        limit=np.min(step[~inside]) if not inside.all() else n
        steps=(loc-loc[seed])*direction[seed]%n
        prev=0.
        for slot in range(first+1,3):
            ids=np.flatnonzero(ok&(slots==slot)&(steps>prev)&(steps<limit))
            if not len(ids):break
            j=ids[np.argmin(steps[ids])]
            prev=steps[j];xy[slot,0]=up[j,0];vis[slot]=True
        return xy,vis.astype(float),float(vis.any())

    def check(self,scene):
        rng=np.random.default_rng(72097)
        maxerr=0.
        for j in range(100):
            i=rng.integers(len(self.route));p=self.route[i]
            pose=dict(x=p[0]+rng.uniform(-.04,.04),y=p[1]+rng.uniform(-.04,.04),
                      yaw=tangent(self.route,i)+math.pi*(j%2)+rng.uniform(-.45,.45))
            tf=self.transform(pose)
            gt=row_targets(self.route,self.model,tf,ROWS)
            xy,v,_=self.observe(pose)
            assert list(v.astype(bool))==[q is not None for q in gt],(pose,gt,v)
            for k,q in enumerate(gt):
                if q is not None:
                    maxerr=max(maxerr,abs(project([q],self.model,tf)[0][0,0]-xy[k,0]))
        assert maxerr<.01,maxerr
        return maxerr


def run(scene,args,reverse):
    oracle=OracleImageRows(scene)
    name="normal_%d_%s"%(scene["slot"],"rev" if reverse else "fwd")
    out=args.out/name
    out.mkdir(parents=True,exist_ok=True)
    if (out/"summary.json").is_file():return
    from road_control import FieldController
    ctl=FieldController(args.controller,{"camera":scene["model"],"drive":scene["config"]["drive"],"edge_band":args.edge_band,"entry_margin":args.entry_margin,"edge_lead_s":args.edge_lead_s,"corner_timing":args.corner_timing},
                        args.lookahead,args.curve_scale)
    pose=scene["starts"][reverse]
    ep=VectorEpisode(dict(layout={"points":scene["route"]},pose=pose),scene["config"],scene["obstacles"],
                     seconds=110,dt=1./21,stall_seconds=8,bidirectional=True)
    errors=[]
    with (out/"trajectory.jsonl").open("w",encoding="utf8") as f:
        while not ep.termination:
            xy,vis,road=oracle.observe(ep.pose)
            pwm,reason=ctl.step(xy,vis,road,.39,10+ep.time,10+ep.time-.032)
            left,right=pwm or (0.,0.)
            row=ep.advance(dict(action=reason if pwm else "stop",reason=ctl.cause,left_pwm=left,right_pwm=right))
            row.update(waypoints_px=xy.tolist(),scores=vis.tolist(),road=road,
                       route_bin=int(ep.route_position(ep.nearest())/ep.route_length*512)%512,
                       controller_decision=ctl.policy.choice if args.controller!="smooth" else None)
            f.write(json.dumps(row,separators=(",",":"))+"\n")
            errors.append(row["cross_track_error_m"])
    result=dict(ep.summary(),center_p95_m=float(np.percentile(errors,95)),route=scene["route"],pose=pose,
                start=scene["slot"],reverse=bool(reverse),seed=scene["seed"],condition="normal",
                oracle=True,split=scene["split"],controller=args.controller,lookahead_m=args.lookahead,
                curve_scale=args.curve_scale,edge_band=args.edge_band,entry_margin_m=args.entry_margin,edge_lead_s=args.edge_lead_s,corner_timing=args.corner_timing)
    tmp=out/"summary.tmp"
    tmp.write_text(json.dumps(result,separators=(",",":")),encoding="utf8");tmp.replace(out/"summary.json")
    print(name,result["termination"],round(result["route_coverage_fraction"],3),
          round(1000*result["mean_cross_track_error_m"],1),round(1000*result["center_p95_m"],1),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("index","lab","out"):p.add_argument(k,type=Path)
    p.add_argument("--controller",choices=["smooth","ground","centered"],default="centered")
    p.add_argument("--lookahead",type=float,default=.10);p.add_argument("--curve-scale",type=float,default=.70)
    p.add_argument("--split",choices=["dev","test"],default="dev")
    p.add_argument("--slots",type=int,nargs="+",default=[0,1,2])
    p.add_argument("--corner-profile",type=Path)
    p.add_argument("--edge-lead-s",type=float,default=0.)
    p.add_argument("--entry-margin",type=float,default=.020)
    p.add_argument("--edge-band",nargs=2,type=float,default=[.93,.988])
    p.add_argument("--check",action="store_true")
    args=p.parse_args();sys.path.insert(0,str(args.lab))
    args.corner_timing=json.loads(args.corner_profile.read_text(encoding="utf8")) if args.corner_profile else None
    index=json.loads(args.index.read_text())
    if args.check:print("maximum reference row error px",OracleImageRows(index["dev0"]).check(index["dev0"]),flush=True)
    else:
        for i in args.slots:
            for reverse in (0,1):
                run(index[args.split+str(i)],args,reverse)
