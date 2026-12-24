# SPDX-License-Identifier: GPL-3.0-or-later
"""Replay training-session camera poses to export onboard RGB and PWM, with no world pose in the teaching file."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from round4_camera import SceneCamera,create_layout,optical_settings
from collect_road import camera_transform


def capture(folder,out):
    meta=json.loads((folder/"summary.json").read_text())
    if not meta["development"] or meta["condition"]!="normal" or meta["oracle"]:
        raise ValueError("Teach with an RGB development run only")
    seed=meta["seed"];cfg,layout=create_layout(seed,"printed")
    camera=SceneCamera(cfg,layout,seed);opt=optical_settings(seed+2923)
    frames=[];commands=[];timing=[];sample=[]
    try:
        for line in (folder/"trajectory.jsonl").open(encoding="utf8"):
            r=json.loads(line);i=r["step"]
            commands.append([r["command"]["left_pwm"],r["command"]["right_pwm"]]);timing.append(r["sim_time_s"])
            if i%3==0:
                camera.move(r["pose_before"])
                frames.append(camera.sensor(camera.render(),"normal",opt,seed+i));sample.append(i)
        cam=dict(camera.model,body_from_camera_opencv=camera_transform(dict(x=0.,y=0.,yaw=0.),layout["camera"]).tolist(),ground_z_m=.003)
        record=dict(camera={k:cam[k] for k in ("width","height","fx","fy","cx","cy","distortion","body_from_camera_opencv","ground_z_m")},
                    drive=cfg["drive"],source="independent RGB development drive",seed=seed,controller=meta["controller"])
        np.savez_compressed(out,rgb=np.array(frames),steps=np.array(sample),pwm=np.array(commands),times=np.array(timing),calibration=json.dumps(record))
    finally:camera.close()
    print(out,len(frames),len(commands),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("episode",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args(sys.argv[sys.argv.index("--")+1:]);capture(a.episode,a.out)
