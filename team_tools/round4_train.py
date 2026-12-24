"""Train only the CUDA road head, choose on validation, and freeze before test inference."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import random
import sys

import numpy as np
import torch
from torch.nn import functional as F
from train_road_focus import cache_features, unique_frames
from round4_data import SPEC
from jetank_ml.common import file_hash, write_json
from jetank_ml.data import metadata
from jetank_ml.learning import infer_dataset
from jetank_ml.model import load_checkpoint, save_checkpoint, state_hash


def domain(r):
    if r["corpus"] in ("round4","edge"):
        if r["surface"]!="printed":
            return "aux"
        return "base" if r["condition"]=="normal" else "light"
    env=r.get("environment_profile","")
    return "base" if not env or "reference" in env else "light" if "backlit" in env else "aux"


def summarize(rows,xy,go,waypoint_go=None,road_go=None):
    dist=[];near=[];held=moved=yes=no=0
    for r,p,g in zip(rows,xy,go):
        lab=r["labels"]
        for j,pt in enumerate(lab["waypoints_px"]):
            if pt is not None and lab["waypoint_valid"][j]:
                err=float(np.linalg.norm(p[j]-np.asarray(pt,dtype=float)))
                dist.append(err)
                if j==0:
                    near.append(err)
        rd,wp=lab["road_visible"],lab["waypoint_visible"][0]
        if rd is True and wp is True:
            yes+=1;held+=int(not g)
        elif rd is False or wp is False:
            no+=1;moved+=int(g)
    extra={}
    if road_go is not None:
        labs=[r["labels"] for r in rows]
        for tag,truth,pred in (("road",[l["road_visible"] for l in labs],road_go),
                               ("near",[l["waypoint_visible"][0] for l in labs],waypoint_go[:,0])):
            pos=sum(v is True for v in truth);neg=sum(v is False for v in truth)
            fn=sum(v is True and not bool(y) for v,y in zip(truth,pred))
            fp=sum(v is False and bool(y) for v,y in zip(truth,pred))
            extra[tag+"_visibility"]=dict(visible=pos,hidden=neg,miss=fn,false_visible=fp,
                miss_rate=fn/pos if pos else None,false_visible_rate=fp/neg if neg else None)
    return dict(**extra,images=len(rows),sessions=len({r["session_id"] for r in rows}),points=len(dist),
                mean=float(np.mean(dist)) if dist else None,p95=float(np.percentile(dist,95)) if dist else None,
                near_points=len(near),near_mean=float(np.mean(near)) if near else None,
                observable=yes,false_hold=held,miss_rate=held/yes if yes else None,
                unobservable=no,false_forward=moved,false_forward_rate=moved/no if no else None,
                excluded_gate=len(rows)-yes-no)


def groups(rows):
    m=defaultdict(list)
    for i,r in enumerate(rows):
        source=r["corpus"]
        m[source+"_all"].append(i)
        if source=="edge":
            if r["condition"]=="normal":
                m["edge_normal"].append(i)
                if r.get("edge_feedback"):m["edge_feedback"].append(i)
                tag=r["scenario"]
                m["edge_"+tag].append(i)
                m["edge_"+r["edge_side"]].append(i)
        elif source=="round3":
            k=r.get("environment_profile") or "original"
            m["old_"+k].append(i)
        else:
            m[r["environment_profile"]].append(i)
            if r["surface"]!="printed":
                m["dark_"+r["color"]].append(i)
    return m


def score(model,features,rows,indices):
    with torch.no_grad():
        preds=[model.road_outputs(v) for v in features.split(64)]
        xy,wp,rd=[torch.cat(k).cpu().numpy() for k in zip(*preds)]
    threshold=math.log(.6/.4)
    go=(wp[:,0]>=threshold)&(rd[:,0]>=threshold)
    return {k:summarize([rows[i] for i in idx],xy[idx],go[idx]) for k,idx in indices.items()}


def order(result,base):
    old,new=result["old_original"],result["printed_normal"]
    base_old=base["old_original"]
    stress=[result["printed_"+c] for c in ("glare","shadow","combined")]
    missed=(old["false_hold"]+new["false_hold"])/(old["observable"]+new["observable"])
    wrong=(old["false_forward"]+new["false_forward"])/max(old["unobservable"]+new["unobservable"],1)
    guard=max(0.,old["mean"]-base_old["mean"])+.25*max(0.,old["p95"]-base_old["p95"])
    obj=(.33*old["mean"]+.25*new["mean"]+.16*new["near_mean"]+.14*result["round3_all"]["mean"]+
         .12*np.mean([v["mean"] for v in stress])+12*missed+4*wrong)
    return (int(guard>0),float(guard),float(obj))


def objective(pred,labels,idx,mirror,beta,near_w):
    xy,v,r=pred
    target=labels["waypoints_px"][idx,:,0]
    target=torch.where(mirror[:,None],224.-target,target)
    weight=labels["waypoint_valid"][idx]*xy.new_tensor([near_w,1.,1.])
    loss=F.smooth_l1_loss(xy[...,0],target,beta=beta,reduction="none")
    wl=(loss*weight).sum()/weight.sum().clamp_min(1)/24.
    wm=labels["waypoint_visible_valid"][idx]*xy.new_tensor([1.65,1.,1.])
    gate=F.binary_cross_entropy_with_logits(v,labels["waypoint_visible"][idx],reduction="none")
    rm=labels["road_visible_valid"][idx]
    road=F.binary_cross_entropy_with_logits(r,labels["road_visible"][idx],reduction="none")
    return wl+.48*(gate*wm).sum()/wm.sum().clamp_min(1)+.30*(road*rm).sum()/rm.sum().clamp_min(1)


def prepare(args):
    torch.manual_seed(args.seed);random.seed(args.seed);np.random.seed(args.seed)
    torch.set_num_threads(2)
    if not torch.cuda.is_available():
        raise ValueError("CUDA required")
    net,record=load_checkpoint(args.parent,SPEC)
    net.configure("road");net.cuda().eval()
    return net,record


def main(args):
    net,record=prepare(args)
    args.out.mkdir(parents=True,exist_ok=True)
    if args.test:
        ds=unique_frames(args.manifest,SPEC,"test")
        rows=ds.rows
        result={}
        # Match the archived round-3 live-forward CUDA evaluation and its 32-image batches.
        for corpus in dict.fromkeys(r["corpus"] for r in rows):
            ds.rows=[r for r in rows if r["corpus"]==corpus]
            _,xy,wp,rd=infer_dataset(net,ds,"cuda",32)
            threshold=math.log(.6/.4)
            go=(wp[:,0]>=threshold)&(rd[:,0]>=threshold)
            for k,idx in groups(ds.rows).items():
                result[k]=summarize([ds.rows[i] for i in idx],xy[idx],go[idx],wp[idx]>=threshold,rd[idx,0]>=threshold)
        write_json(args.out/"fixed_test.json",dict(checkpoint_sha256=file_hash(args.parent),
                   device=torch.cuda.get_device_name(),metrics=result))
        return
    if (args.out/"selection.json").exists():
        raise ValueError("Completed selection already exists")
    tr,va=[unique_frames(args.manifest,SPEC,k) for k in ("train","val")]
    fx,labels=cache_features(net.backbone,tr,40,1,mirror=True)
    vf,_=cache_features(net.backbone,va,48,0)
    gr=groups(va.rows)
    baseline=score(net,vf[0],va.rows,gr)
    original={k:v.clone() for k,v in net.road_head.state_dict().items()}
    pools=defaultdict(list)
    for i,r in enumerate(tr.rows):
        source="center_focus" if args.center_focus and r.get("center_focus") else r["corpus"]
        if args.feedback and r.get("edge_feedback"):source="burst"
        pools[domain(r),source].append(i)
    pools={k:torch.tensor(v,device="cuda") for k,v in pools.items()}
    counts={("base","round3"):24,("base","round4"):26,("light","round3"):4,("light","round4"):26,
            ("aux","round3"):12,("aux","round4"):8}
    variants={"balanced":(.00023,6.,1.18),"near":(.00014,4.,1.55)}
    if args.center_focus:
        counts.update({("base","round3"):18,("base","round4"):14,("base","center_focus"):18,
                       ("light","round4"):20,("light","center_focus"):6})
        variants={"balanced":(.00012,5.,1.35),"near":(.000075,4.,1.65)}
    if args.edge_focus:
        counts={("base","round3"):12,("base","round4"):18,("light","round3"):4,
                ("light","round4"):12,("aux","round3"):7,("aux","round4"):5,
                ("base","edge"):36,("light","edge"):6}
        variants={"edge_balanced":(.00015,4.,2.),"edge_near":(.000085,3.,2.4)}
    if args.feedback:
        counts[("base","edge")]=22
        counts[("base","burst")]=14
        variants={"burst":(.000095,3.,2.1),"burst_near":(.000065,3.,2.4)}
    hist=[];best=None;best_weights=None
    for name,(lr,beta,near_w) in variants.items():
        net.road_head.load_state_dict(original)
        opt=torch.optim.AdamW(net.road_head.parameters(),lr=lr,weight_decay=.013)
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,args.epochs,eta_min=lr*.14)
        steps=math.ceil(len(tr)*1.25/100)
        for epoch in range(1,args.epochs+1):
            total=torch.zeros((),device="cuda")
            for _ in range(steps):
                idx=torch.cat([pool[torch.randint(len(pool),(counts[k],),device="cuda")] for k,pool in pools.items()])
                view=torch.randint(len(fx),(len(idx),),device="cuda")
                loss=objective(net.road_outputs(fx[view,idx]),labels,idx,view>=len(fx)//2,beta,near_w)
                opt.zero_grad(set_to_none=True);loss.backward()
                torch.nn.utils.clip_grad_norm_(net.road_head.parameters(),4.);opt.step()
                total+=loss.detach()
            sched.step()
            if not torch.isfinite(total):
                raise ValueError("Non-finite training loss")
            metrics=score(net,vf[0],va.rows,gr)
            rank=order(metrics,baseline)
            if args.edge_focus:
                old=metrics["old_original"];edge=metrics["edge_normal"]
                bias=metrics["edge_outermost"]
                # Compare only validation sessions. Count a complete gate miss and a false advance separately.
                guard=max(0.,old["mean"]-baseline["old_original"]["mean"]-1.)
                cost=(18*edge["miss_rate"]+21*edge["false_forward_rate"]+7*bias["miss_rate"]+
                      .33*edge["near_mean"]+.15*metrics["printed_normal"]["near_mean"]+.03*rank[-1])
                if args.feedback:
                    hard=metrics["edge_feedback"]
                    cost+=12*hard["miss_rate"]+12*hard["false_forward_rate"]+.2*hard["near_mean"]
                rank=(int(guard>0),float(guard),float(cost))
            entry=dict(variant=name,epoch=epoch,validation=metrics,rank=rank,loss=float(total)/steps)
            hist.append(entry)
            if best is None or tuple(best["rank"])>rank:
                best=entry
                best_weights={k:v.clone() for k,v in net.road_head.state_dict().items()}
            if epoch%5==0:
                print(name,epoch,round(metrics["printed_normal"]["mean"],2),round(metrics["old_original"]["mean"],2),flush=True)
    net.road_head.load_state_dict(best_weights)
    assert state_hash(net.backbone.state_dict())==record["backbone_hash"]
    meta=metadata(args.manifest,SPEC)
    ckpt=args.out/"road_following.pt"
    save_checkpoint(ckpt,net,SPEC,"road",initialization=record["initialization"],trained_tasks=["road"],
        source_backbone_hash=record["backbone_hash"],dataset_version=meta["dataset_version"],split_version=meta["split_version"],
        metrics=best["validation"],thresholds=SPEC["thresholds"],epoch=best["epoch"],smoke_limited=False,deployment_ready=False)
    write_json(args.out/"history.json",hist)
    write_json(args.out/"selection.json",dict(best=best,parent_sha256=file_hash(args.parent),
       checkpoint_sha256=file_hash(ckpt),validation_parent=baseline,train=len(tr),val=len(va),seed=args.seed,
       torch=torch.__version__,cuda=torch.version.cuda,device=torch.cuda.get_device_name(),backbone_hash=record["backbone_hash"],
       counts={str(k):v for k,v in counts.items()},epochs=args.epochs))
    sys.path.insert(0,str(args.lab))
    from field_model import export_field
    export_field(ckpt,SPEC,args.out)
    print("exported",best["variant"],best["epoch"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for key in ("manifest","parent","out","lab"):
        parser.add_argument(key,type=Path)
    parser.add_argument("--test",action="store_true")
    parser.add_argument("--feedback",action="store_true")
    parser.add_argument("--edge-focus",action="store_true")
    parser.add_argument("--center-focus",action="store_true")
    parser.add_argument("--epochs",type=int,default=28)
    parser.add_argument("--seed",type=int,default=61429)
    main(parser.parse_args())
