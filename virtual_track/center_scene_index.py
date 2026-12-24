# SPDX-License-Identifier: GPL-3.0-or-later
"""Register R4 starting poses and calibration for independent development oracle driving."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from collect_road import camera_transform
from round4_camera import SceneCamera, create_layout
from round4_drive import starts


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args(sys.argv[sys.argv.index("--")+1:])
    index={}
    for split,base in (("dev",738000),("test",925000)):
        for slot in range(3):
            seed=base+slot*131
            config,layout=create_layout(seed,"printed")
            cam=SceneCamera(config,layout,seed)
            try:
                poses=starts(cam,slot,split=="dev")
                model={k:cam.model[k] for k in ("projection","width","height","fx","fy","cx","cy","distortion")}
                model["body_from_camera_opencv"]=camera_transform({"x":0.,"y":0.,"yaw":0.},layout["camera"]).tolist()
                model["ground_z_m"]=.003
                item=dict(config=config,route=layout["points"],model=model,obstacles=cam.obstacles,
                          starts=poses,seed=seed,slot=slot,split=split)
                index[split+str(slot)]=item
            finally:
                cam.close()
    args.out.write_text(json.dumps(index,separators=(",",":")),encoding="utf8")

if __name__=="__main__":
    main()
