from pathlib import Path
import argparse
import json
import sys
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT/'virtual_track'),str(ROOT/'mobilenetv2_tools')]
import numpy as np
from inference_worker import Predictor
from course_control import confidence
from PIL import Image
parser=argparse.ArgumentParser(description="Recheck identical stored camera probes with the two heads.")
parser.add_argument("baseline",type=Path,help="Original study and seed 90/91 camera recordings")
parser.add_argument("candidate",type=Path)
parser.add_argument("--out",type=Path)
args=parser.parse_args()
folder=args.candidate
prior=args.baseline
predict=Predictor(folder/'study/study.onnx')
old=Predictor(prior/'study/study.onnx')
all_cases=[]
for seed in [90,91]:
    ref=prior/'full90/probes' if seed==90 else prior
    cases=json.loads((ref/'results.json').read_text(encoding='utf8'))['rows'] if seed==90 else json.loads((prior/'recorded_probes.json').read_text(encoding='utf8'))
    for row in cases:
        rgb=np.array(Image.open(ref/row['image']).convert('RGB'))
        prev,_=old.predict(rgb,[0.,0.])
        pp,pr=confidence(prev[0],old.spec)
        assert pr[9]==row['allow'] and np.allclose(pp[9],row['probabilities'],atol=.00001)
        pred,_=predict.predict(rgb,[0.,0.])
        p,allowed=confidence(pred[0],predict.spec)
        row.update(seed=seed,new=p[9].tolist(), new_allow=bool(allowed[9]),image=str((ref/row['image']).resolve()))
        all_cases.append(row)
for key in ('allow','new_allow'):
    for kind in sorted({r['kind'] for r in all_cases}):
        t=[r for r in all_cases if r['kind']==kind]
        print(key,kind,sum(r[key] for r in t),len(t))
(args.out or folder/'probes.json').write_text(json.dumps(all_cases,ensure_ascii=False),encoding='utf8')
