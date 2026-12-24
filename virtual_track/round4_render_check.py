# SPDX-License-Identifier: GPL-3.0-or-later
"""Cross-check the persistent calibrated RGB sensor against native EEVEE disk renders."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from round4_camera import SceneCamera,create_layout,optical_settings
from renderer import render_sensor_rgb
from camera_effects import write_jpeg

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args(sys.argv[sys.argv.index("--")+1:])
    a.out.mkdir(exist_ok=True,parents=True)
    trials=[]
    for session,pose in (("s000","p0"),("s004","p3"),("s011","p6")):
        rec=json.loads((a.data/session/"session.json").read_text())
        row=next(r for r in rec["rows"] if r["image_id"]==f"{session}_{pose}_normal")
        c,l=create_layout(rec["seed"],"printed");cam=SceneCamera(c,l,rec["seed"])
        try:
            cam.move(row["pose"]);frame=dict(layout=l,pose=row["pose"],seed=row["noise_seed"],objects=[])
            cam.scene.eevee.taa_render_samples=8
            _,native,_=render_sensor_rgb(cam.scene,frame,c,scratch=str(a.out))
            rgb=cam.sensor(cam.render(),"normal",rec["lighting"],row["noise_seed"])
            err=np.abs(native.astype(float)-rgb)
            for label,im in (("native",native),("persistent",rgb)):
                write_jpeg(a.out/f"{session}_{pose}_{label}.jpg",im,c["jpeg"])
            trials.append(dict(id=row["image_id"],mae_dn=float(err.mean()),p95_abs_dn=float(np.percentile(err,95))))
        finally:
            cam.close()
    (a.out/"native_comparison.json").write_text(json.dumps(trials,indent=1))
    print(trials,flush=True)
if __name__=="__main__":
    main()
