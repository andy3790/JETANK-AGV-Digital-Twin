"""GPU fit of the frozen-encoder stripe decoder and a direction-free visual turning preview."""
import argparse
import json
from io import BytesIO
from pathlib import Path
import shutil
import tempfile
from zipfile import ZipFile

import cv2
import numpy as np
import onnxruntime as ort
import torch
from torch import nn
from torch.nn import functional as F
from image_follow_data import EDGE, YELLOW, OUTPUT, PRIOR, MatCamera
from field_recordings import load, save, sha
from train_field_mask import MEAN, STD, TrackMask
from yellow_recovery import RecoveryTeacher
from yellow_merge_planner import Lookup


class TurnPreview(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(3,24,3,2,1), nn.ReLU(), nn.Conv2d(24,32,3,2,1),
                                 nn.ReLU(), nn.Flatten(), nn.Linear(32*7*7,160), nn.ReLU(), nn.Linear(160,1))

    def forward(self, grid):
        return self.net(grid).tanh()


class ImageRoad(TrackMask):
    def __init__(self, checkpoint):
        super().__init__(checkpoint)
        self.preview = TurnPreview()

    def encode(self, image):
        values = [F.avg_pool2d(image,4)]
        x = image
        for i, layer in enumerate(self.features):
            x = layer(x)
            if i in (3,6,13):
                values.append(x if i==3 else F.interpolate(x,scale_factor=2 if i==6 else 4,mode="nearest"))
        return torch.cat(values,dim=1)

    def forward(self, image):
        return self.decode(self.encode(image)), self.preview(F.avg_pool2d(image,8))


def normalize(u8):
    return ((u8.astype(np.float32)/255 - MEAN) / STD).transpose(0,3,1,2).copy()


def fit_masks(net, root, rows, epochs):
    features, labels, splits, origins = [], [], [], []
    chosen = [r for r in rows if r["split"] in ("train","val")]
    net.eval()
    with torch.no_grad():
        for i in range(0,len(chosen),32):
            part=chosen[i:i+32]
            rgb=np.stack([cv2.imread(str(root/r["image"]))[:,:,::-1] for r in part])
            x=torch.from_numpy(normalize(rgb)).cuda()
            features.append(net.encode(x).half().cpu())
            # Majority coverage of each output cell preserves thin or lightly clipped ink.
            target=[]
            for r in part:
                mask=cv2.imread(str(root/r["mask"]),cv2.IMREAD_GRAYSCALE)
                votes=np.stack([cv2.resize((mask==c).astype(np.float32),(56,56),interpolation=cv2.INTER_AREA)
                                for c in (0,1,2,255)])
                target.append(np.array([0,1,2,255],np.uint8)[votes.argmax(0)])
            labels.append(torch.tensor(np.stack(target),dtype=torch.uint8))
            splits.extend(r["split"] for r in part)
            origins.extend(r["source"] for r in part)
    feats=torch.cat(features).cuda()
    yy=torch.cat(labels).cuda()
    del features,labels
    tr=np.flatnonzero(np.array(splits)=="train")
    reg=np.flatnonzero(np.array(origins)=="registered_photo")
    va=torch.tensor(np.flatnonzero(np.array(splits)=="val"),device="cuda")
    weights=torch.tensor([.36,1.9,2.4],device="cuda")
    optimizer=torch.optim.AdamW(net.decode.parameters(),lr=.0014)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,epochs,eta_min=.00014)
    best,history=None,[]
    for ep in range(epochs):
        ids=torch.tensor(np.concatenate((tr,np.tile(reg,12))),device="cuda")
        net.decode.train()
        for batch in ids[torch.randperm(len(ids),device="cuda")].split(40):
            with torch.autocast("cuda",dtype=torch.bfloat16):
                logits=net.decode(feats[batch].float())
                loss=F.cross_entropy(logits,yy[batch].long(),weight=weights,ignore_index=255)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        schedule.step()
        net.eval()
        with torch.no_grad():
            metric=np.mean([float(F.cross_entropy(net.decode(feats[b].float()),yy[b].long(),weight=weights,ignore_index=255)) for b in va.split(40)])
        history.append(float(metric))
        if best is None or metric<best[0]:
            best=(metric,{k:v.detach().cpu().clone() for k,v in net.decode.state_dict().items()},ep+1)
        if ep%4==0 or ep==epochs-1:
            print("mask epoch",ep+1,"val",round(metric,4),flush=True)
    net.decode.load_state_dict(best[1])
    return dict(validation_loss=history, best_epoch=best[2])


def teacher_targets(poses, reverse, teachers, planner, teacher_mode):
    targets=np.empty(len(poses),np.float32)
    for idx,teacher in enumerate(teachers):
        sel=reverse==idx
        if not sel.any():
            continue
        sample=poses[sel]
        pred,w=teacher.labels(sample)
        # For outer-road examples the target is a short arc on the photographed ink.
        # Short camera-only bends no longer need an offset centreline to put a fixed row on-screen.
        s_on,_,_=teacher.closest(teacher.source,sample)
        aim=teacher.source.at(s_on+teacher.sign*.102)
        heading=np.column_stack((np.cos(sample[:,2]),np.sin(sample[:,2])))
        delta=aim-sample[:,:2]-.006*heading
        lateral=heading[:,0]*delta[:,1]-heading[:,1]*delta[:,0]
        follow=np.clip(.2*lateral/np.maximum(.002,(delta*delta).sum(axis=1)),-1,1)
        if teacher_mode=="arc":
            pred[:,0]=follow*(1-w)+pred[:,0]*w
        if idx==0:
            u,cost=planner.lookup(sample)
            s,e,_=teacher.closest(teacher.source,sample)
            progress=(s-teacher.end+teacher.source.length/2)%teacher.source.length-teacher.source.length/2
            near=np.clip((progress+.27)/.065,0,1)*np.clip((.235-progress)/.06,0,1)
            mix=np.maximum(w,near*np.clip((e-.018)/.046,0,1))*np.clip((104-cost)/24,0,1)
            pred[:,0]=(1-mix)*pred[:,0]+mix*u
        targets[sel]=pred[:,0]
    return targets


def fit_preview(net, root, rows, epochs, teacher_mode):
    archive=YELLOW/"data/original_mat_rgb_21600.zip"
    with np.load(YELLOW/"training/source_guides.npz") as z:
        teachers=[RecoveryTeacher(z[k],k) for k in ("fwd","rev")]
    planner=Lookup(YELLOW/"training/acute_guide_grid.npz")
    twin=MatCamera(load(PRIOR))
    # Area-pooled supervision at the same field of view as the full RGB input.
    for key in ("forward","left","ground"):
        setattr(twin,key,getattr(twin,key)[2::4,2::4])
    data={k:[[],[]] for k in ("train","val")}
    sizes={}
    def append(split,grid,target):
        data[split][0].append(normalize(np.asarray(grid)))
        data[split][1].append(target)
    with ZipFile(archive) as z:
        for name in sorted(n for n in z.namelist() if n.endswith("/session.json")):
            spec=json.loads(z.read(name))
            split=spec["split"]
            if split not in data:
                continue
            with np.load(BytesIO(z.read(name.replace("session.json","frames.npz")))) as d:
                poses,rev=d["poses"],d["reverse"]
                label=teacher_targets(poses,rev,teachers,planner,teacher_mode)
                append(split,d["grid"],label)
                grid=np.stack([cv2.resize(twin.render(p)[0],(28,28),interpolation=cv2.INTER_AREA) for p in poses])
                append(split,grid,label)
    for split in data:
        mat=[r for r in rows if r["split"]==split and r["source"]=="mat" and not r.get("negative")]
        grids=np.stack([cv2.resize(cv2.imread(str(root/r["image"]))[:,:,::-1],(28,28),interpolation=cv2.INTER_AREA) for r in mat])
        append(split,grids,teacher_targets(np.asarray([r["pose"] for r in mat]),np.array([r["reverse"] for r in mat]),teachers,planner,teacher_mode))
        sizes[split]=sum(len(g) for g in data[split][0])
    X,Y=[torch.from_numpy(np.concatenate(v)).cuda() for v in data["train"]]
    V,T=[torch.from_numpy(np.concatenate(v)).cuda() for v in data["val"]]
    optimizer=torch.optim.AdamW(net.preview.parameters(),lr=.0013,weight_decay=.003)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,epochs,eta_min=.00009)
    best,history=None,[]
    for ep in range(epochs):
        for ids in torch.randperm(len(X),device="cuda").split(256):
            x=X[ids].clone()
            n=len(x)
            x=x*(.82+.37*torch.rand((n,1,1,1),device="cuda")) + .16*torch.randn((n,1,1,1),device="cuda")
            x+=.045*torch.randn((n,3,1,1),device="cuda")
            y=Y[ids]
            flip=torch.rand(n,device="cuda")<.35
            x[flip]=x[flip].flip(-1)
            y=torch.where(flip,-y,y)
            loss=F.smooth_l1_loss(net.preview(x)[:,0],y,beta=.15)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        scheduler.step()
        with torch.no_grad():
            mae=(torch.cat([net.preview(q)[:,0] for q in V.split(512)])-T).abs().mean().item()
        history.append(mae)
        if best is None or mae<best[0]:
            best=(mae,{k:v.detach().cpu().clone() for k,v in net.preview.state_dict().items()},ep+1)
        if ep%10==0 or ep==epochs-1:
            print("steering epoch",ep+1,"val turn MAE",round(mae,4),flush=True)
    net.preview.load_state_dict(best[1])
    return dict(samples=sizes,best_epoch=best[2],teacher=teacher_mode,validation_turn_mae=history,source_sha256=sha(archive))


def export(net, root, rows, out):
    net=net.cpu().eval()
    selected=[r for r in rows if r["split"]=="val"][::83][:8]
    bgr=np.stack([cv2.imread(str(root/r["image"])) for r in selected])
    x=torch.tensor(normalize(bgr[:,:,:,::-1]))
    with torch.no_grad():
        mask,turn=[q.numpy() for q in net(x)]
        torch.onnx.export(net,x[:1],str(out/"auto_track.onnx"),dynamo=False,opset_version=11,
                          input_names=["image"],output_names=["route_logits","steering"])
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=2
    runtime=ort.InferenceSession(str(out/"auto_track.onnx"),opt,providers=["CPUExecutionProvider"])
    errors=np.zeros(2)
    for i,inp in enumerate(x):
        for j,(actual,expected) in enumerate(zip(runtime.run(None,{"image":inp.numpy()[None]}),(mask[i:i+1],turn[i:i+1]))):
            np.testing.assert_allclose(actual,expected,rtol=.0003,atol=.0003)
            errors[j]=max(errors[j],np.max(abs(actual-expected)))
    np.savez_compressed(out/"mask_reference.npz",bgr=bgr,logits=mask,steering=turn)
    return errors.tolist()


def train(dataset, out, mask_epochs, turn_epochs, mask_parent=None, teacher_mode="arc"):
    if out.exists():
        raise FileExistsError(out)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA training device required")
    torch.manual_seed(251125)
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    data=load(dataset/"dataset.json")
    if data["control_space"]!="image" or data["profile_sha256"]!=sha(PRIOR):
        raise ValueError("Image-following dataset/profile mismatch")
    rows=data["rows"]
    groups={k:sorted({r["session"] for r in rows if r["split"]==k}) for k in ("train","val","test")}
    if any(not g for g in groups.values()) or sum(map(len,groups.values()))!=len(set().union(*groups.values())):
        raise ValueError("Session splits overlap or are empty")
    backbone=EDGE/"models/road_following.pt"
    net=ImageRoad(torch.load(backbone,map_location="cpu",weights_only=False)).cuda().eval()
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage=Path(tmp)/"candidate"
        stage.mkdir()
        if mask_parent is None:
            mask=fit_masks(net,dataset,rows,mask_epochs)
        else:
            previous=load(mask_parent/"auto_candidate.json")
            if previous["dataset_sha256"]!=sha(dataset/"dataset.json") or previous["sha256"]["road_following_auto.pt"]!=sha(mask_parent/"road_following_auto.pt"):
                raise ValueError("Mask parent/dataset mismatch")
            state=torch.load(mask_parent/"road_following_auto.pt",map_location="cpu",weights_only=True)["model_state"]
            net.decode.load_state_dict({k[7:]:v for k,v in state.items() if k.startswith("decode.")})
            mask=dict(load(mask_parent/"training_results.json")["mask"],parent_sha256=previous["sha256"]["road_following_auto.pt"])

        torch.cuda.empty_cache()
        turn=fit_preview(net,dataset,rows,turn_epochs,teacher_mode)
        torch.save(dict(model_state=net.state_dict(),architecture="ImageRoad-v1",backbone_sha256=sha(backbone)),stage/"road_following_auto.pt")
        parity=export(net,dataset,rows,stage)
        shutil.copyfile(PRIOR,stage/"field_profile.json")
        names=("auto_track.onnx","mask_reference.npz","field_profile.json","road_following_auto.pt")
        save(stage/"auto_candidate.json",dict(control_space="image",status="candidate_for_field_test",sha256={n:sha(stage/n) for n in names},
             track_probability=.47,sessions=groups,onnx_max_abs=parity,dataset_sha256=sha(dataset/"dataset.json"),gpu=torch.cuda.get_device_name()))
        save(stage/"training_results.json",dict(mask=mask,steering=turn,reference_errors=parity))
        stage.rename(out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",type=Path,default=OUTPUT/"dataset")
    p.add_argument("--out",type=Path,default=OUTPUT/"candidate")
    p.add_argument("--mask-epochs",type=int,default=19)
    p.add_argument("--turn-epochs",type=int,default=46)
    p.add_argument("--mask-parent",type=Path)
    p.add_argument("--teacher",choices=("guide","arc"),default="arc")
    a=p.parse_args()
    train(a.dataset,a.out,a.mask_epochs,a.turn_epochs,a.mask_parent,a.teacher)
