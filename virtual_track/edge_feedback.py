# SPDX-License-Identifier: GPL-3.0-or-later
"""Render raw sensor bursts around failed development drives with new poses and seeds."""
import argparse
import json
import math
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from round4_camera import SceneCamera,create_layout,optical_settings
from camera_effects import oiio
from center_oracle import OracleImageRows
from geometry import initial_pose_clear
from jetank_ml.camera import project


def near_extended(oracle,pose):
    tf=oracle.transform(pose)
    xyz=oracle.xyz
    uv,_,_=project(xyz,oracle.model,tf)
    y=uv[:,1];other=np.roll(y,-1)
    ids=np.flatnonzero((y<=200.5)!=(other<=200.5))
    if not len(ids):return None
    a=xyz[ids];delta=xyz[(ids+1)%len(xyz)]-a
    t=(200.5-y[ids])/(other[ids]-y[ids])
    q=a+t[:,None]*delta;u,_,_=project(q,oracle.model,tf)
    ok=(abs(u[:,1]-200.5)<.05)&(((q-tf[:3,3])@tf[:3,2])>0)&(u[:,0]>-47)&(u[:,0]<271)
    if not ok.any():return None
    candidates=u[ok,0]
    return float(candidates[np.argmin(abs(candidates-112.))])


def png(file,rgb):
    target=oiio.ImageOutput.create(str(file));spec=oiio.ImageSpec(224,224,3,oiio.UINT8)
    if not target.open(str(file),spec):raise OSError(str(file))
    target.write_image(np.ascontiguousarray(rgb));target.close()


def render(i,args,anchors,sc):
    seed=3370000+i*71
    name=f"burst{i:03d}";root=args.out/name;root.mkdir(parents=True,exist_ok=True)
    if (root/"session.json").exists():return
    rng=np.random.default_rng(seed)
    cfg,layout=create_layout(seed,"printed")
    cam=SceneCamera(cfg,layout,seed);oracle=OracleImageRows(sc);optics=optical_settings(seed+13939)
    if i==0:(args.out/"room_obstacles.json").write_text(json.dumps(cam.obstacles))
    rows=[]
    cases=[("outermost",.65,5.5),("fringe",5.5,14.),("approach",14.,43.),("just_hidden",-8.,-.65)]
    try:
        for side in (0,1):
            for k,(tag,lo,hi) in enumerate(cases):
                group=[a for a in anchors if a["side"]==side]
                for attempt in range(1700):
                    a=group[rng.integers(len(group))]
                    p=a["pose"];ang=p["yaw"];along=rng.uniform(-.055,.055);lat=rng.uniform(-.025,.025)
                    pose=dict(x=p["x"]+math.cos(ang)*along-math.sin(ang)*lat,y=p["y"]+math.sin(ang)*along+math.cos(ang)*lat,
                              yaw=ang+rng.uniform(-.22,.22))
                    if not initial_pose_clear(pose,cam.obstacles,cfg,layout["camera"]):continue
                    u=near_extended(oracle,pose)
                    if u is None or not lo<=(224-u if side else u)<=hi:continue
                    cam.move(pose);gt,sem,dep,mask=cam.truth();q=gt["geometric_points"][0]
                    if (lo<0 and q is not None) or (lo>0 and (q is None or abs(q[0]-u)>2.)):continue
                    break
                else:raise RuntimeError((i,tag,side))
                stem=f"p{side*4+k:02d}";clean=cam.render()
                np.savez_compressed(root/(stem+".npz"),semantic=sem,depth_m=dep.astype("float16"),route=mask)
                for t in range(2):
                    noise=seed*23+(side*4+k)*3+t
                    file=stem+f"_raw{t}.png";png(root/file,cam.sensor(clean,"normal",optics,noise))
                    rows.append(dict(**gt,case=tag,side="right" if side else "left",reverse=a["reverse"],pose=pose,
                        intended_u=u,source_trial=a["trial"],source_step=a["step"],image_id=name+"_"+file[:-4],
                        image=name+"/"+file,condition="normal",evidence=name+"/"+stem+".npz",pose_id=name+"_"+stem,
                        noise_seed=noise,optics=optics))
    finally:cam.close()
    tmp=root/"session.tmp";tmp.write_text(json.dumps(dict(session=name,seed=seed,lighting=optics,
            split="train" if i<24 else "val" if i<27 else "test",surface="printed",color=None,glossy=None,
            route=layout["points"],line_width_m=layout["line_width"],rows=rows),separators=(",",":")))
    tmp.replace(root/"session.json");print(name,len(rows),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for key in ("index","anchors","out"):p.add_argument(key,type=Path)
    p.add_argument("--first",type=int,default=0);p.add_argument("--last",type=int,default=30)
    a=p.parse_args(sys.argv[sys.argv.index("--")+1:])
    anchors=json.loads(a.anchors.read_text());sc=json.loads(a.index.read_text())["dev0"]
    for i in range(a.first,a.last):render(i,a,anchors,sc)
