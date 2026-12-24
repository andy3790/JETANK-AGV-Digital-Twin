"""Replay independent normal/erased/recovered RGB through the actual ONNX and steering gates."""
import argparse
import io
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
from round4_extinction import inference


def main(args):
    sys.path.insert(0,str(args.lab))
    from road_control import FieldController
    index=json.loads(args.index.read_text(encoding="utf8"))
    corners=json.loads(args.corner_profile.read_text(encoding="utf8"))
    models={k:inference(getattr(args,k)) for k in ("previous","updated")}
    report={}
    with ZipFile(args.archive) as archive:
        for slot in range(3):
            sc=index["test"+str(slot)]
            for rev in ("fwd","rev"):
                key="normal_%d_%s"%(slot,rev)
                with np.load(io.BytesIO(archive.read("start_evidence/"+key+".npz"))) as saved:
                    images={k:saved[k] for k in ("normal","erased")}
                trials={}
                for name,predict in models.items():
                    mode="taught" if name=="updated" else "centered"
                    cal=dict(camera=sc["model"],drive=sc["config"]["drive"],corner_timing=corners,
                             teaching_map=args.map if mode=="taught" else None,edge_band=[.89,.98],
                             edge_lead_s=.03,entry_margin=.02)
                    controller=FieldController(mode,cal,.10,.62)
                    preds={kind:predict(im) for kind,im in images.items()}
                    rows=[]
                    for i,phase in enumerate(["normal"]*8+["erased"]*8+["normal"]*12):
                        xy,vis,road=preds[phase]
                        now=10+i/21
                        cmd,_=controller.step(xy,vis,road,.39,now,now-.032,rgb=images[phase])
                        rows.append(dict(phase=phase,near=float(vis[0]),road=float(road),cause=controller.cause,
                                         moving=bool(cmd and max(cmd)>0)))
                    off=rows[8:16]
                    trials[name]=dict(started=rows[7]["moving"],stopped_first=not off[0]["moving"],
                        erased_forward=sum(r["moving"] for r in off),recovered=any(r["moving"] for r in rows[16:]),frames=rows)
                report[key]=trials
    args.out.write_text(json.dumps(report,indent=1),encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("index","lab","archive","previous","updated","map","corner_profile","out"):
        p.add_argument(name,type=Path)
    main(p.parse_args())
