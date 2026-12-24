# SPDX-License-Identifier: GPL-3.0-or-later
"""Score each registered start using RGB/depth, and capture a same-pose optical extinction sequence."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from round4_camera import SceneCamera,create_layout
from camera_effects import write_jpeg

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--trials",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args(sys.argv[sys.argv.index("--")+1:])
    a.out.mkdir(parents=True,exist_ok=True)
    for report in sorted(a.trials.glob("*/summary.json")):
        s=json.loads(report.read_text());slot,cond,seed=s["start"],s["condition"],s["seed"]
        prefix=a.out/report.parent.name
        if prefix.with_suffix(".npz").exists():
            continue
        surface="printed" if not cond.startswith("dark_") else cond
        c,layout=create_layout(seed,surface,["purple","charcoal","navy"][slot],slot%2==1)
        cam=SceneCamera(c,layout,seed)
        try:
            cam.move(s["pose"])
            meta,sem,dep,route=cam.truth()
            buffers=dict(semantic=sem,route=route)
            if cond=="normal":
                clean=cam.render()
                buffers["normal"]=cam.sensor(clean,"normal",s["optics"],seed)
                # Extended optical veil: maximum transmitted spatial contrast < 1 DN.
                washed=np.rint(clean*.002+np.array([254,253,250])*.998).astype(np.uint8)
                buffers["erased"]=cam.sensor(washed,"normal",s["optics"],seed)
                write_jpeg(prefix.with_suffix(".jpg"),buffers["erased"],c["jpeg"])
            np.savez_compressed(prefix.with_suffix(".npz"),**buffers)
        finally:
            cam.close()
    print("start evidence",len(list(a.out.glob("*.npz"))),flush=True)
if __name__=="__main__":
    main()
