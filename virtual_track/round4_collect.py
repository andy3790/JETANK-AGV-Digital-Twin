# SPDX-License-Identifier: GPL-3.0-or-later
"""Generate session-disjoint Blender camera pairs and preserve geometric evidence."""
import argparse
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from round4_camera import SceneCamera, create_layout, optical_settings
from camera_effects import write_jpeg
from collect_road import pose_candidate
from geometry import initial_pose_clear, nearest_path, tangent


def design():
    cases=[]
    for i in range(120):
        k=i//3
        cases.append(("printed",["glare","shadow","combined"][i%3],
                      "train" if k<28 else "val" if k<34 else "test"))
    for i in range(60):
        k=i//2
        cases.append((["dark_reference","dark_cycle"][i%2],"normal",
                      "train" if k<21 else "val" if k<25+i%2 else "test"))
    return cases


def junction_pose(layout,reverse,phase,rng):
    path=layout["points"][::-1] if reverse else layout["points"]
    branches=(layout.get("reference_map") or {}).get("branches") or layout.get("extra_branches")
    if not branches:
        return None
    branch=rng.choice(branches)
    end=rng.choice([branch[0],branch[-1]])
    _,idx,_,_,_,_=nearest_path(path,end)
    distance=[.41,.29,.14][phase]+rng.uniform(-.038,.038)
    while distance>0:
        prev=(idx-1)%len(path)
        distance-=math.dist(path[idx][:2],path[prev][:2])
        idx=prev
    a=tangent(path,idx)
    lat=rng.uniform(-.055,.055)
    return dict(x=path[idx][0]-lat*math.sin(a),y=path[idx][1]+lat*math.cos(a),
                yaw=a+rng.uniform(-.24,.24))


def collect(args,i,surface,effect,split,anchors=None):
    name=(args.focus_prefix if anchors else "s")+f"{i:03d}"
    seed=(args.focus_seed if anchors else 614000)+i*37
    folder=args.out/name
    folder.mkdir(parents=True,exist_ok=True)
    prev=folder/"session.json"
    repair=args.finish_pairs and not anchors and surface=="printed" and i>=36
    if prev.exists() and (not repair or json.loads(prev.read_text()).get("photometry_version")==2):
        return
    if repair and not prev.exists():
        raise ValueError("Finish the initial session before enriching its paired frames")
    color=["purple","charcoal","navy"][(i//2)%3]
    glossy=(i//6)%2==1
    config,layout=create_layout(seed,surface,color,glossy)
    camera=SceneCamera(config,layout,seed)
    if i==0:
        (args.out/"room_obstacles.json").write_text(json.dumps(camera.obstacles))
    optics=optical_settings(seed+13577)
    rows=[]
    keep={}
    if repair:
        existing=json.loads(prev.read_text())
        keep={j:[r for r in existing["rows"] if r["pose_id"].endswith(f"_p{j}")] for j in range(8)}
    try:
        for j in range(8):
            hard_spot=(surface=="printed" and i>=36 and i//3%3==0 and effect!="shadow" and j in (0,2,4,6))
            change_end=(surface=="printed" and i>=36 and j==7 and ((i//3)%4==0)!=(i%3==0))
            if repair and not hard_spot and not change_end:
                rows.extend(keep[j])
                continue
            noise=seed*17+j
            rng=random.Random(noise)
            reverse=bool((i+j)%2)
            cases=["junction_entry","junction_apex","junction_exit","curve_left","curve_right",
                   "recover_left","recover_right","straight_left" if i%3 else "lost"]
            if surface=="dark_cycle":
                cases[:3]=["straight_right","heading_left","heading_right"]
            case=cases[j]
            if not anchors and surface=="printed" and i>=36 and j==7:
                case="lost" if (i//3)%4==0 else "straight_left"
            for attempt in range(240):
                if anchors:
                    base=anchors[(i*8+j)%len(anchors)]
                    reverse=base["reverse"]
                    p=base["pose"]
                    offset=[-.11,0,.095][(i+j)%3]+rng.uniform(-.045,.045)
                    lat=rng.uniform(-.068,.068)
                    angle_range=.46
                    if args.tight_focus:
                        offset=[-.055,0.,.045][(i+j)%3]+rng.uniform(-.022,.022)
                        lat=rng.uniform(-.033,.033)
                        angle_range=.22
                    a=p["yaw"]
                    pose=dict(x=p["x"]+math.cos(a)*offset-math.sin(a)*lat,
                              y=p["y"]+math.sin(a)*offset+math.cos(a)*lat,
                              yaw=a+rng.uniform(-angle_range,angle_range))
                    case=["failure_entry","failure","failure_exit"][(i+j)%3]
                elif case.startswith("junction"):
                    pose=junction_pose(layout,reverse,j,rng)
                else:
                    pose=pose_candidate(layout["points"],layout["camera"],case,rng,reverse,curve_min_deg=15)
                if pose is None or not initial_pose_clear(pose,camera.obstacles,config,layout["camera"]):
                    continue
                camera.move(pose)
                meta,sem,depth,route=camera.truth()
                if not anchors and ((case=="lost" and meta["route_pixels"]>4) or
                                    (case!="lost" and not any(meta["geometric_visible"]) and attempt<70)):
                    continue
                break
            else:
                raise ValueError((name,j,case,"no feasible pose"))
            frame_optics=dict(optics)
            if hard_spot and meta["geometric_points"][0] is not None and not anchors:
                near=meta["geometric_points"][0]
                angle=pose["yaw"]-optics["light_azimuth"]
                frame_optics.update(hotspot=[near[0]/224.-.17*math.sin(angle),near[1]/224.],
                                    radius=.39,glare_gain=2.75)
            clean=camera.render()
            stem=f"p{j}"
            np.savez_compressed(folder/(stem+".npz"),semantic=sem,depth_m=depth.astype("float16"),route=route)
            for cond in (["normal",effect] if surface=="printed" else ["normal"]):
                file=stem+"_"+cond+".jpg"
                write_jpeg(folder/file,camera.sensor(clean,cond,frame_optics,noise),config["jpeg"])
                rows.append(dict(image_id=name+"_"+file[:-4],image=name+"/"+file,condition=cond,
                                 evidence=name+"/"+stem+".npz",pose_id=name+"_"+stem,pose=pose,
                                 reverse=reverse,case=case,noise_seed=noise,optics=frame_optics,**meta))
    finally:
        camera.close()
    record=dict(photometry_version=2 if repair else 1,session=name,seed=seed,lighting=optics,split=split,surface=surface,
                color=color if surface!="printed" else None,glossy=glossy if surface!="printed" else None,
                route=layout["points"],line_width_m=layout["line_width"],rows=rows)
    tmp=folder/"session.tmp"
    tmp.write_text(json.dumps(record,separators=(",",":")),encoding="utf8")
    tmp.replace(folder/"session.json")
    print(name,split,len(rows),flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--first",type=int,default=0)
    p.add_argument("--last",type=int,default=180)
    p.add_argument("--focus",type=Path)
    p.add_argument("--focus-prefix",default="focus")
    p.add_argument("--focus-seed",type=int,default=884000)
    p.add_argument("--tight-focus",action="store_true")
    p.add_argument("--finish-pairs",action="store_true")
    args=p.parse_args(sys.argv[sys.argv.index("--")+1:])
    if args.focus:
        anchors=json.loads(args.focus.read_text(encoding="utf8"))
        jobs=[("printed",["glare","shadow","combined"][i%3],"train") for i in range(30)]
    else:
        anchors=None
        jobs=design()
    for i in range(args.first,min(len(jobs),args.last)):
        collect(args,i,*jobs[i],anchors=anchors)


if __name__=="__main__":
    main()
