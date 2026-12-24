"""Binary RGB-only inference bridge for Blender's separate Python runtime."""
import sys
from pathlib import Path
import numpy as np
import onnxruntime as ort
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"mobilenetv2_tools"))
from jetank_ml.common import read_json
from jetank_ml.motion import candidates

opts=ort.SessionOptions()
opts.intra_op_num_threads=opts.inter_op_num_threads=1
session=ort.InferenceSession(sys.argv[1],sess_options=opts,providers=["CPUExecutionProvider"])
spec=read_json(Path(__file__).resolve().parents[1]/"mobilenetv2_tools/configs/contract_motion_v6.json")
feed={}
if any(x.name=="motions" for x in session.get_inputs()):
    feed["motions"]=candidates(spec,[0.,0.]).astype("float32")[None]
mean=np.array([.485,.456,.406],np.float32)
std=np.array([.229,.224,.225],np.float32)
while True:
    raw=sys.stdin.buffer.read(224*224*3)
    if not raw:
        break
    rgb=np.frombuffer(raw,np.uint8).reshape(224,224,3).astype("float32")/255.
    feed["image"]=np.ascontiguousarray(((rgb-mean)/std).transpose(2,0,1)[None])
    outputs=session.run(["waypoints_px","waypoint_visible_logits","road_visible_logit"],feed)
    sys.stdout.buffer.write(np.concatenate([v.ravel() for v in outputs]).astype("<f4").tobytes())
    sys.stdout.buffer.flush()
