"""Train and validate a local near-row road head with the original global head and backbone frozen."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from round4_data import SPEC
from jetank_ml.edge_refiner import EdgeRefiner
from jetank_ml.model import load_checkpoint,save_checkpoint,state_hash
from jetank_ml.common import file_hash,write_json
from jetank_ml.data import metadata

MEAN=torch.tensor([.485,.456,.406]).view(1,3,1,1)
STD=torch.tensor([.229,.224,.225]).view(1,3,1,1)


def subset(rows,split):
    return [r for r in rows if r["split"]==split and r.get("surface") and "evidence" in r]


def cache(rows):
    crops=[];masks=[];labels=[]
    for r in rows:
        path=Path(r["image"]);rgb=np.asarray(Image.open(path).convert("RGB"))
        with np.load(path.parent.parent/r["evidence"]) as z: mask=z["route"]
        wp=r["labels"]["waypoint_visible"][0];rd=r["labels"]["road_visible"]
        xy=r["labels"]["waypoints_px"][0]
        for right in (False,True):
            sl=slice(-1,-81,-1) if right else slice(0,80)
            img=rgb[152:224,sl];seg=mask[152:224,sl]
            crops.append(img.copy());masks.append(seg.reshape(18,4,20,4).mean((1,3)).astype(np.float16))
            x=(224.-xy[0] if right else xy[0]) if xy is not None else None
            if r["corpus"]=="edge" and ((r["edge_side"]=="right")==right) and r["scenario"] in ("just_hidden","outside"):
                x=224.-r["intended_u"] if right else r["intended_u"]
            local=(x is not None and -40.<x<68.)
            target_visible=float(wp is True and rd is True and local)
            gate_known=wp is not None and (rd is not None or wp is False)
            # Unannotated offscreen distances in older sessions do not teach relevance at the border.
            rel_known=local or xy is not None or not seg[40:58,:12].any()
            labels.append([x if local else 0.,float(local),target_visible,float(gate_known),
                           float(rel_known),float(r["corpus"]=="edge")])
    byte=torch.tensor(np.stack(crops),device="cuda").permute(0,3,1,2)
    return byte,torch.tensor(np.stack(masks),device="cuda"),torch.tensor(labels,device="cuda",dtype=torch.float32)


def normalized(x):
    return (x.float()/255.-MEAN.to(x.device))/STD.to(x.device)


def evaluate(model,batch):
    frames,_,y=batch
    with torch.no_grad():
        dist,vis,rel=map(torch.cat,zip(*[model.evidence(normalized(f))[:3] for f in frames.split(128)]))
    keep=y[:,5]>0
    go=(vis>=math.log(.6/.4))&(rel>1.65)
    yes=keep&(y[:,2]>0)&(y[:,3]>0)&(y[:,0]<43.)
    no=keep&(y[:,1]>0)&(y[:,0]<0)&(y[:,3]>0)
    wrong=keep&(y[:,1]==0)&(y[:,4]>0)
    return dict(pos=int(yes.sum()),miss=int((yes&~go).sum()),neg=int(no.sum()),false_forward=int((no&go).sum()),
                unrelated_false=int((wrong&go).sum()),mae=float((dist[yes]-y[yes,0]).abs().mean()))


def train(args):
    torch.manual_seed(269974);np.random.seed(269974);torch.set_num_threads(2)
    if not torch.cuda.is_available():raise ValueError("CUDA training required")
    rows=[json.loads(l) for l in args.manifest.open(encoding="utf8")]
    tr,va=[cache(subset(rows,sp)) for sp in ("train","val")]
    frames,maps,ys=tr;net=EdgeRefiner().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=38,eta_min=.00008)
    ids=torch.arange(len(frames),device="cuda")
    pools=[ids[(ys[:,5]==1)&(ys[:,1]==1)],ids[(ys[:,5]==1)&(ys[:,1]==0)],ids[ys[:,5]==0]]
    # Include ordinary/crossing negatives and completely washed-out inputs.
    hist=[];best=None
    for epoch in range(1,39):
        net.train()
        for j in range(56):
            ix=torch.cat([v[torch.randint(len(v),(n,),device="cuda")] for v,n in zip(pools,(52,14,46))])
            rgb=frames[ix].float()/255.;target=ys[ix].clone();mask=maps[ix].float()
            gain=.89+.22*torch.rand(len(ix),1,1,1,device="cuda")
            rgb=(rgb*gain+(torch.rand(len(ix),1,1,1,device="cuda")-.5)*.045).clamp(0,1)
            if j%3==0:
                rgb[-4:]=(.94+.06*torch.rand((4,1,1,1),device="cuda"))*torch.ones_like(rgb[-4:])
                target[-4:,:]=target.new_tensor([0.,0.,0.,1.,1.,0.])
                mask[-4:]=0.
            x,vis,rel,logits=net.evidence((rgb-MEAN.cuda())/STD.cuda())
            def mean(v,w):return (v*w).sum()/w.sum().clamp_min(1)
            pos=target[:,1]
            distance=mean(F.smooth_l1_loss(x,target[:,0],reduction="none",beta=1.6),pos)/10.
            rv=mean(F.binary_cross_entropy_with_logits(rel,pos,reduction="none"),target[:,4])
            vg=mean(F.binary_cross_entropy_with_logits(vis,target[:,2],reduction="none"),target[:,3]*(.30+.70*pos))
            seg=F.binary_cross_entropy_with_logits(logits[:,0],mask,weight=1+1.5*mask)
            loss=distance+.45*rv+.9*vg+.32*seg
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),5.);opt.step()
        sched.step();net.eval()
        m=evaluate(net,va)
        rank=1.05*m['miss']/m['pos']+1.35*m['false_forward']/m['neg']+.005*m['unrelated_false']+.023*m['mae']
        hist.append(dict(epoch=epoch,rank=rank,**m))
        if best is None or rank<best[0]:
            best=(rank,epoch,{k:v.detach().cpu().clone() for k,v in net.state_dict().items()})
        if epoch%5==0:print(epoch,m,flush=True)
    args.out.mkdir(parents=True,exist_ok=True)
    torch.save(best[2],args.out/"edge_weights.pt")
    write_json(args.out/"edge_selection.json",dict(epoch=best[1],validation=hist[best[1]-1],history=hist,
                    train_crops=len(frames),validation_crops=len(va[0]),device=torch.cuda.get_device_name(),
                    manifest_sha256=file_hash(args.manifest)))


def fuse(args):
    base,record=load_checkpoint(args.parent,SPEC)
    base.edge_refiner=EdgeRefiner(args.revision)
    source=args.weights or args.out
    if args.revision=="near_border_v3":
        scene=json.loads(args.calibration.read_text(encoding="utf8"))["dev0"]
        base.edge_refiner.boundary.calibrate(scene["model"],scene["config"]["track"]["line_width_m"])
    state=base.edge_refiner.state_dict()
    state.update(torch.load(source/"edge_weights.pt",map_location="cpu",weights_only=True))
    base.edge_refiner.load_state_dict(state);base.eval()
    args.out.mkdir(parents=True,exist_ok=True)
    meta=metadata(args.manifest,SPEC)
    ckpt=args.out/"road_following.pt"
    save_checkpoint(ckpt,base,SPEC,"road",initialization=record["initialization"],trained_tasks=["road"],
        source_backbone_hash=record["backbone_hash"],dataset_version=meta["dataset_version"],split_version=meta["split_version"],
        metrics=read_selection(source),thresholds=SPEC["thresholds"],epoch=record["epoch"],smoke_limited=False,
        deployment_ready=False,global_head_sha256=file_hash(args.parent))
    check,loaded=load_checkpoint(ckpt,SPEC)
    assert loaded["backbone_hash"]==record["backbone_hash"] and state_hash(check.road_head.state_dict())==state_hash(base.road_head.state_dict())
    sys.path.insert(0,str(args.lab))
    from field_model import export_field
    export_field(ckpt,SPEC,args.out)
    print("fused",file_hash(ckpt),flush=True)


def read_selection(folder):
    return json.loads((folder/"edge_selection.json").read_text())["validation"]


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("manifest","out"):p.add_argument(k,type=Path)
    p.add_argument("--parent",type=Path);p.add_argument("--lab",type=Path)
    p.add_argument("--weights",type=Path);p.add_argument("--revision",choices=["near_border_v1","near_border_v2","near_border_v3"],default="near_border_v1")
    p.add_argument("--calibration",type=Path)
    args=p.parse_args()
    if args.parent:fuse(args)
    else:train(args)
