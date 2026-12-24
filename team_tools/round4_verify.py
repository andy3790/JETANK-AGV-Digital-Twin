"""Verify the primary split, preserved old test, train-only focus, frozen weights and ONNX contract."""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
import torch
import numpy as np
import onnxruntime as ort
from round4_data import SPEC
from jetank_ml.common import file_hash
from jetank_ml.data import validate
from jetank_ml.model import load_checkpoint,state_hash

def lines(p):
    with p.open(encoding="utf8") as f:
        for l in f:yield json.loads(l)

def key(r):
    return (r["id"],r["session_id"],r["image_sha256"],r["labels"]["waypoints_px"],
            r["labels"]["waypoint_visible"],r["labels"]["road_visible"])
def main(a):
    d=a.root
    initial=d/"data/new.jsonl";focus=d/"data/new_focus.jsonl";joint=d/"combined_focus.jsonl"
    checks=validate(focus,SPEC)
    validate(joint,SPEC)
    rows=list(lines(initial));all_rows=list(lines(focus))
    assert all_rows[:len(rows)]==rows and all(r["split"]=="train" for r in all_rows[len(rows):])
    by_pose=defaultdict(list)
    for row in rows:by_pose[row["pose_id"]].append(row)
    for pp in by_pose.values():
        assert len({row["split"] for row in pp})==len({tuple(row["pose"].values()) for row in pp})==1
        assert len(pp)==(2 if pp[0]["surface"]=="printed" else 1)
        assert len({r["condition"] for r in pp})==len(pp)
        assert len({r["image_seed"] for r in pp})==1
    expected={};old_count=0
    for row in lines(a.old):
        if row["split"]=="test":expected.setdefault(row["image_sha256"],key(row))
    for row in lines(joint):
        if row["corpus"]=="round3" and row["split"]=="test":
            assert expected[row["image_sha256"]]==key(row)
            old_count+=1
    assert old_count==len(expected)==218
    prev,pr=load_checkpoint(a.previous,SPEC)
    curr,cr=load_checkpoint(d/"reinforced/road_following.pt",SPEC)
    assert pr["backbone_hash"]==cr["backbone_hash"]
    assert state_hash(prev.collision_head.state_dict())==state_hash(curr.collision_head.state_dict())
    assert state_hash(prev.road_head.state_dict())!=state_hash(curr.road_head.state_dict())
    ck=d/"reinforced"
    ref=json.loads((ck/"road_field_fp32.reference.json").read_text())
    assert ref["onnx_sha256"]==file_hash(ck/"road_field_fp32.onnx") and ref["checkpoint_sha256"]==file_hash(ck/"road_following.pt")
    o=ort.SessionOptions();o.intra_op_num_threads=1
    ses=ort.InferenceSession(str(ck/"road_field_fp32.onnx"),sess_options=o,providers=["CPUExecutionProvider"])
    assert [(x.name,x.shape) for x in ses.get_inputs()]==[("image",[1,3,224,224])]
    from PIL import Image
    torch.set_num_threads(2)
    maxerr={};names=[x.name for x in ses.get_outputs()]
    for row in all_rows[11::357]:
        with Image.open(d/"data"/row["image"]) as im:
            x=(np.asarray(im).astype(np.float32)/255-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32)
        x=np.ascontiguousarray(x.transpose(2,0,1)[None])
        actual=ses.run(None,{"image":x})
        with torch.inference_mode():pt=curr.road_outputs(curr.backbone(torch.from_numpy(x)))
        for name,v,pred in zip(names,actual,pt):
            np.testing.assert_allclose(v,pred.numpy(),atol=2e-4,rtol=2e-4)
            maxerr[name]=max(maxerr.get(name,0),float(np.abs(v-pred.numpy()).max()))
    totals=Counter(str(row["labels"]["waypoint_visible"][j]) for row in rows for j in range(3))
    audit=dict(base_split=dict(Counter(r["split"] for r in rows)),base_image_count=len(rows),focus_count=len(all_rows)-len(rows),
        base_poses=len(by_pose),paired_initial_mat_poses=sum(len(p)==2 for p in by_pose.values()),base_row_visibility=dict(totals),
        groups=dict(Counter(r["environment_profile"] for r in rows)),total_split=checks["counts"]["splits"],
        preserved_unique_round3_test=old_count,round3_manifest_sha256=file_hash(a.old),new_manifest_sha256=file_hash(initial),
        joint_manifest_sha256=file_hash(joint),focus_manifest_sha256=file_hash(focus),
        parent_sha256=file_hash(a.previous),candidate_sha256=ref["checkpoint_sha256"],onnx_sha256=ref["onnx_sha256"],
        frozen_backbone=cr["backbone_hash"],unchanged_collision_head=True,trained_road_head=True,
        onnx_image_tests=len(all_rows[11::357]),onnx_image_max_abs_difference=maxerr,onnx_outputs=names)
    (d/"verification.json").write_text(json.dumps(audit,indent=1))
    print("verified",old_count,"legacy test images;",len(all_rows),"new images;",maxerr)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("root","old","previous"):p.add_argument(k,type=Path)
    main(p.parse_args())
