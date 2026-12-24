import argparse
import csv
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT/'virtual_track'),str(ROOT/'mobilenetv2_tools')]
import numpy as np
from jetank_ml.common import contract, read_jsonl, resolve_image, file_hash
from jetank_ml.data import validate
from inference_worker import Predictor
from course_control import confidence
from PIL import Image
parser=argparse.ArgumentParser(description="Score the same valid motion candidates on a collision study.")
parser.add_argument("study",type=Path,help="Folder containing study/study.onnx")
parser.add_argument("name",choices=("standard","fresh","unseen"))
parser.add_argument("manifests",type=Path,nargs="+")
parser.add_argument("--out",type=Path,help="Output folder, defaults to study folder")
args=parser.parse_args()
folder=args.study
name=args.name
out=args.out or folder
out.mkdir(exist_ok=True,parents=True)
spec=contract(ROOT/"mobilenetv2_tools/configs/contract_motion_v6.json")
paths=args.manifests
kit=Predictor(folder/'study/study.onnx')
data=[]
for file in paths:
    validate(file,spec)
    for r in read_jsonl(file):
        if name!="fresh" and r["split"]!="test":continue
        image=resolve_image(file,r)
        assert file_hash(image)==r["image_sha256"]
        with Image.open(image) as im: rgb=np.asarray(im.convert('RGB'))
        outputs,_=kit.predict(rgb,r['motions'][0][3:])
        assert np.allclose(kit.last_motions,r["motions"])
        p,permit=confidence(outputs[0],spec)
        l=r['labels']
        for j, m in enumerate(r["motions"]):
            if not l["collision_valid"][j]:continue
            truth=l['collision'][j]
            data.append(dict(id=r['id'],image=str(image),sha=r["image_sha256"],scenario=r["scenario"],speed=m[0],turn=m[1],ego=m[3],omega=m[4],motion=j,truth=truth,permit=bool(permit[j]),clear=p[j,0],blocked=p[j,1],unknown=p[j,2],argmax=int(p[j].argmax())))
def count(part):
    bad=[q for q in part if q['truth']==1]
    clear=[q for q in part if q['truth']==0]
    return dict(images=len(set(q['sha'] for q in part)),n=len(part),danger=len(bad),miss=sum(q['permit'] for q in bad),ok=len(clear),refused=sum(not q['permit'] for q in clear),danger_photos=len(set(q['sha'] for q in bad)),miss_photos=len(set(q['sha'] for q in bad if q['permit'])))
res=dict(all=count(data))
for k in sorted(set(q["scenario"] for q in data)):
    res[k]=count([q for q in data if q['scenario']==k])
for speed in [0,.08,.16]:
    for straight in [False,True]:
        if straight and speed==0:continue
        res[str(speed)+('_straight' if straight else '')]=count([q for q in data if abs(q["speed"]-speed)<.00001 and (not straight or q["turn"]==0)])
print(name,res["all"])
with (out/(name+'.csv')).open('w',encoding='utf8',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
(out/(name+'.json')).write_text(json.dumps(res,indent=1))
