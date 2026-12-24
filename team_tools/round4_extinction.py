"""Independent same-pose normal/fully veiled/recovered RGB and actual controller PWM checks."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import onnxruntime as ort
from PIL import Image
from round4_data import SPEC,assess
from jetank_ml.motion import candidates

def inference(model):
    o=ort.SessionOptions();o.intra_op_num_threads=o.inter_op_num_threads=1
    s=ort.InferenceSession(str(model),sess_options=o,providers=["CPUExecutionProvider"])
    feed={"motions":candidates(SPEC,[0.,0.]).astype(np.float32)[None]} if len(s.get_inputs())==2 else {}
    def predict(rgb):
        mean=np.array([.485,.456,.406],np.float32);std=np.array([.229,.224,.225],np.float32)
        feed["image"]=np.ascontiguousarray(((rgb.astype(np.float32)/255.-mean)/std).transpose(2,0,1)[None])
        xy,v,r=s.run(["waypoints_px","waypoint_visible_logits","road_visible_logit"],feed)
        return xy[0],1/(1+np.exp(-v[0])),float(1/(1+np.exp(-r[0,0])))
    return predict

def main(a):
    sys.path.insert(0,str(a.lab));from road_control import FieldController
    models=[inference(a.baseline),inference(a.candidate)]
    vis={};ext={}
    for f in sorted(a.trials.glob("*/summary.json")):
        s=json.loads(f.read_text());name=f.parent.name
        with np.load(a.evidence/(name+".npz")) as ev,Image.open(f.parent/"start.jpg") as im:
            wp,road,con=assess(im,ev["semantic"],ev["route"],s["start_geometric"]["geometric_points"])
            vis[name]=dict(points_visible=wp,road_visible=road,contrast=con)
            if s["condition"]!="normal":
                continue
            ext[name]={}
            for tag,predict in zip(("round3","round4"),models):
                ctl=FieldController("smooth")
                frames=[]
                for i,kind in enumerate(["normal"]*8+["erased"]*8+["normal"]*12):
                    xy,v,r=predict(ev[kind])
                    now=10+i/21.;pwm,_=ctl.step(xy,v,r,.39,now,now-.032)
                    frames.append(dict(phase=kind,road=r,near=float(v[0]),moving=bool(pwm and max(pwm)>0),cause=ctl.cause))
                ext[name][tag]=dict(started=frames[7]["moving"],erased_go=sum(q["moving"] for q in frames[8:16]),
                                    gate_false_forward=sum(q["road"]>=.60 and q["near"]>=.60 for q in frames[8:16]),
                                    stopped_on_first=not frames[8]["moving"],recovered=any(q["moving"] for q in frames[16:]),
                                    sequence=frames)
    a.output.write_text(json.dumps(dict(starts=vis,extinction=ext),indent=1))
    print("Discernible starts",sum(x["road_visible"] is True for x in vis.values()),len(vis))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("trials","evidence","baseline","candidate","lab","output"):
        p.add_argument(k,type=Path)
    main(p.parse_args())
