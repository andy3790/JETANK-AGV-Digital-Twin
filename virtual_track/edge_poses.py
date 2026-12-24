"""Sample near-row edge cases by inverse projection; the six registered starts are excluded."""
import argparse
import json
import math
from pathlib import Path
import numpy as np
from center_oracle import OracleImageRows
from geometry import initial_pose_clear
from jetank_ml.camera import pixels_to_ground


def design(scene, reserved, anchors, i):
    rng=np.random.default_rng(2699000+i*53)
    model=scene["model"]
    route=np.asarray(scene["route"])
    segments=np.roll(route,-1,axis=0)-route
    lengths=np.linalg.norm(segments,axis=1)
    cumulative=np.cumsum(lengths)
    oracle=OracleImageRows(scene)
    reserved=np.array([[p["x"],p["y"],p["yaw"]] for p in reserved])
    fails=np.array([[r["pose"]["x"],r["pose"]["y"]] for r in anchors])
    def at(s):
        s%=cumulative[-1]
        j=int(np.searchsorted(cumulative,s,side="right"))%len(route)
        return route[j]+segments[j]*(s-cumulative[j]+lengths[j])/lengths[j]
    result=[]
    bands={"outermost":(.7,5.5),"fringe":(5.5,14.),"approach":(14.,42.),
           "just_hidden":(-7.,-.8),"outside":(-37.,-8.),"interior":(43.,110.)}
    for side in (0,1):
        for reverse in (0,1):
            for case,(lo,hi) in bands.items():
                for attempt in range(6000):
                    x=float(rng.uniform(lo,hi))
                    u=224.-x if side else x
                    ground=pixels_to_ground([[u,200.5]],model)[0]
                    dist=rng.uniform(0,cumulative[-1])
                    anchor=at(dist)
                    # Sample either the incoming chassis tangent or the direction at the observed stripe.
                    sign=-1 if reverse else 1
                    ds=dist-sign*rng.uniform(.01,.24)
                    direction=sign*(at(ds+.022)-at(ds-.022))
                    yaw=math.atan2(direction[1],direction[0])+rng.uniform(-.84,.84)
                    c,s=math.cos(yaw),math.sin(yaw)
                    pos=anchor-np.array([c*ground[0]-s*ground[1],s*ground[0]+c*ground[1]])
                    frac=np.clip(np.sum((pos-route)*segments,axis=1)/lengths**2,0,1)
                    delta=pos-route-frac[:,None]*segments
                    j=np.argmin(np.sum(delta**2,axis=1))
                    bound=.023 if (i+side+reverse)%3==0 else .068
                    if np.linalg.norm(delta[j])>bound or sign*(segments[j]@[c,s])/lengths[j]<.69:continue
                    if case!="interior" and (i+side+reverse)%4==0 and attempt<440 and np.linalg.norm(fails-pos,axis=1).min()>.095:continue
                    near_start=(np.linalg.norm(reserved[:,:2]-pos,axis=1)<.005)&(np.cos(reserved[:,2]-yaw)>math.cos(.025))
                    if near_start.any():continue
                    pose=dict(x=float(pos[0]),y=float(pos[1]),yaw=yaw)
                    if not initial_pose_clear(pose,scene["obstacles"],scene["config"],scene["config"]["camera"]):continue
                    xy,vis,_=oracle.observe(pose)
                    if x<0 and vis[0] or x>0 and (not vis[0] or abs(xy[0,0]-u)>1.7):continue
                    result.append(dict(case=case,side="right" if side else "left",reverse=bool(reverse),pose=pose,
                                       intended_u=u,reference_arc_m=float(dist)))
                    break
                else:raise RuntimeError((i,side,reverse,case))
    rng.shuffle(result)
    return dict(session=f"edge{i:03d}",seed=2699000+i*53,split="train" if i<48 else "val" if i<56 else "test",poses=result)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("index","anchors","out"):p.add_argument(k,type=Path)
    p.add_argument("--first",type=int,default=0);p.add_argument("--last",type=int,default=64)
    a=p.parse_args()
    index=json.loads(a.index.read_text());anchors=json.loads(a.anchors.read_text())
    reserved=[p for i in range(3) for p in index["test"+str(i)]["starts"]]
    a.out.mkdir(parents=True,exist_ok=True)
    for i in range(a.first,a.last):
        f=a.out/f"edge{i:03d}.json"
        data=design(index["dev0"],reserved,anchors,i)
        f.write_text(json.dumps(data,separators=(",",":")),encoding="utf8")
        print(i,len(data["poses"]),flush=True)
