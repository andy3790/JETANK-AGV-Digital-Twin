# SPDX-License-Identifier: GPL-3.0-or-later
"""Render independent edge-visible, edge-hidden and corner-approach sessions on the original mat."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from round4_camera import SceneCamera,create_layout,optical_settings
from camera_effects import write_jpeg


def collect(data,out,i):
    name=data["session"]; seed=data["seed"]
    dest=out/name;dest.mkdir(parents=True,exist_ok=True)
    complete=dest/"session.json"
    if complete.exists():return
    cfg,layout=create_layout(seed,"printed")
    cam=SceneCamera(cfg,layout,seed)
    optics=optical_settings(seed+13939);rows=[]
    try:
        if i==0:(out/"room_obstacles.json").write_text(json.dumps(cam.obstacles))
        for j,case in enumerate(data["poses"]):
            cam.move(case["pose"])
            gt,sem,depth,route=cam.truth()
            xy=gt["geometric_points"][0]
            if case["case"] in ("just_hidden","outside"):
                assert xy is None,(name,j,xy,case)
            elif xy is None or abs(xy[0]-case["intended_u"])>2.:
                raise ValueError((name,j,xy,case))
            stem=f"p{j:02d}"
            np.savez_compressed(dest/(stem+".npz"),semantic=sem,depth_m=depth.astype("float16"),route=route)
            clean=cam.render()
            conditions=["normal"]
            if j%6==i%6:conditions.append(("shadow","glare","combined")[(i+j//6)%3])
            for cond in conditions:
                noise=seed*31+j
                file=stem+"_"+cond+".jpg"
                write_jpeg(dest/file,cam.sensor(clean,cond,optics,noise),cfg["jpeg"])
                rows.append(dict(**case,**gt,image_id=name+"_"+file[:-4],image=name+"/"+file,condition=cond,
                                 evidence=name+"/"+stem+".npz",pose_id=name+"_"+stem,noise_seed=noise,optics=optics))
    finally:cam.close()
    record=dict(session=name,seed=seed,lighting=optics,split=data["split"],surface="printed",
                color=None,glossy=None,route=layout["points"],line_width_m=layout["line_width"],rows=rows)
    tmp=complete.with_suffix(".tmp");tmp.write_text(json.dumps(record,separators=(",",":")),encoding="utf8");tmp.replace(complete)
    print(name,len(rows),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for key in ("poses","out"):p.add_argument(key,type=Path)
    p.add_argument("--first",type=int,default=0);p.add_argument("--last",type=int,default=64)
    a=p.parse_args(sys.argv[sys.argv.index("--")+1:])
    for i in range(a.first,a.last):
        collect(json.loads((a.poses/f"edge{i:03d}.json").read_text()),a.out,i)
