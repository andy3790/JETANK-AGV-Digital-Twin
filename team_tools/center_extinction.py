"""Exercise the actual RGB visibility gates through complete washout and recovery."""
import argparse
import io
import json
from pathlib import Path
import sys
from zipfile import ZipFile
import numpy as np
from round4_extinction import inference


def run(args):
    sys.path.insert(0,str(args.lab))
    from road_control import FieldController
    scenes=json.loads(args.index.read_text(encoding="utf8"))
    models={"round4":inference(args.original),"supplement":inference(args.supplement)}
    report={}
    with ZipFile(args.evidence) as z:
        for slot in range(3):
            scene=scenes[f"test{slot}"]
            calibration={"camera":scene["model"],"drive":scene["config"]["drive"]}
            for direction in ("fwd","rev"):
                name=f"normal_{slot}_{direction}"
                with np.load(io.BytesIO(z.read(f"start_evidence/{name}.npz"))) as frame:
                    scores={k:{kind:predict(frame[kind]) for kind in ("normal","erased")} for k,predict in models.items()}
                report[name]={}
                for model,cached in scores.items():
                    for mode in ("smooth","ground","centered"):
                        ctl=FieldController(mode,calibration)
                        trajectory=[]
                        for i,kind in enumerate(["normal"]*8+["erased"]*8+["normal"]*12):
                            xy,v,road=cached[kind]
                            now=10+i/21
                            cmd,_=ctl.step(xy,v,road,.39,now,now-.032)
                            trajectory.append({"rgb":kind,"pwm":cmd or (0.,0.),"cause":ctl.cause})
                        erased=[max(x["pwm"]) for x in trajectory[8:16]]
                        report[name][model+"_"+mode]=dict(started=max(trajectory[7]["pwm"])>0,
                            stopped_first=erased[0]==0, forward=sum(x>0 for x in erased),
                            recovered=any(max(x["pwm"])>0 for x in trajectory[16:]),frames=trajectory)
    args.out.write_text(json.dumps(report,indent=1),encoding="utf8")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for key in ("index","lab","evidence","original","supplement","out"):
        p.add_argument(key,type=Path)
    run(p.parse_args())
