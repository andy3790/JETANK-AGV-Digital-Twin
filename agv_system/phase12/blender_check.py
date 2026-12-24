# SPDX-License-Identifier: GPL-3.0-or-later
"""Run using the simulator's actual camera module from Blender, outside the AGV."""
import argparse
import csv
import json
from pathlib import Path
import sys

import bpy
import numpy as np


def render(sim,out):
    sys.path.insert(0,str(sim.resolve()))
    from geometry import load_config, sample_frame, sample_layout
    from renderer import build_scene, render_sensor_rgb, write_png
    from camera_effects import model_from_config, inverse_pixels, project_xy
    cfg = load_config(sim/"config.json")
    profile = json.loads(Path(__file__).with_name("lens.json").read_text(encoding="utf8"))
    out.mkdir(parents=True,exist_ok=True)
    cfg["randomization"]["obstacle_count"] = [0,0]
    cfg["track"]["routes"] = ["outer"]
    cfg["render"].update(engine="CYCLES",samples=3,denoise=True)
    frame = sample_frame(cfg,sample_layout(cfg,42),"on_track",42)
    build_scene(frame,cfg)
    scene = bpy.context.scene
    scene.render.use_persistent_data = True
    # Use the simulator's measured trajectory to include a straight and a pad.
    with (sim/"calibration/field_v2/trajectories.csv").open(encoding="utf8") as handle:
        pose = min(csv.DictReader(handle),key=lambda row:abs(float(row["real_x_W"])+.09)
                   +abs(float(row["real_y_W"])+.36)+abs(float(row["real_yaw_rad"])))
    rig = scene.objects["Jetank_Rig"]
    side = cfg["track"]["map_side_m"]
    rig.location.x = float(pose["real_x_W"])*side
    rig.location.y = float(pose["real_y_W"])*side
    rig.rotation_euler.z = float(pose["real_yaw_rad"])
    bpy.context.view_layer.update()
    for name,patch in (("default",{}),("field",profile)):
        cam = dict(cfg["camera"],**patch)
        frame["layout"]["camera"] = cam
        model = model_from_config(cfg,cam)
        x,y = inverse_pixels(model)
        # Independently evaluate the simulator's scalar forward projection.
        points = np.array([project_xy(a,b,model) for a,b in zip(x.flat,y.flat)])
        ij = np.indices(x.shape)[::-1].reshape(2,-1).T
        maximum = float(abs(points-ij-.5).max())
        if maximum>1e-6:
            raise ValueError("ray round trip")
        clean,_,used = render_sensor_rgb(scene,frame,cfg,scratch=out)
        if list(used["distortion"])!=list(model["distortion"]):
            raise ValueError("unexpected camera override")
        write_png(out/(name+".png"),clean)
        np.savez_compressed(out/(name+".npz"),rays=np.stack([x,y],axis=-1),
                            coefficients=model["distortion"],max_error=maximum)
        print("BLENDER_CAMERA",name,model["distortion"],maximum,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sim",type=Path)
    parser.add_argument("out",type=Path)
    args = parser.parse_args(sys.argv[sys.argv.index("--")+1:])
    render(args.sim,args.out)
