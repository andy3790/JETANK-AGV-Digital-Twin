"""Continue a verified Collision Lab v6 delivery using frozen backbone features.

No original or new test rows participate in optimization, early stopping, or
hyperparameter selection. Mirroring inverts both commanded and observed yaw.
"""
import argparse
from collections import defaultdict
import copy
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
from PIL import Image, ImageEnhance
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT/"mobilenetv2_tools")]
from jetank_ml import team
from jetank_ml.common import file_hash, read_json, read_jsonl, resolve_image, write_json
from jetank_ml.data import metadata, validate, save_manifest, rebase_rows
from jetank_ml.model import state_hash, save_checkpoint
from jetank_ml.preprocess import preprocess


def assemble(paths, output, spec, limit=0):
    rows, sources = [], []
    for manifest in paths:
        if limit and manifest==paths[-1]:
            batch = []
            for i in range(limit):
                for domain in ("course","mat"):
                    batch.extend(read_jsonl(manifest.parent/"labels"/f"{domain}_{i:03d}.jsonl"))
        else:
            validate(manifest,spec)
            batch = read_jsonl(manifest)
        rows.extend(rebase_rows(batch,manifest,output))
        sources.append(str(manifest.relative_to(output.parents[2])) if not limit else "pilot")
    save_manifest(output,rows,spec,dict(sources=sources,training="verified collision head continuation"))
    return rows


def feature_bank(model,spec,items,device,views,seed):
    rng = random.Random(seed)
    features=[]
    with torch.no_grad():
        for v in range(views):
            batches=[]
            for start in range(0,len(items),48):
                batch=[]
                for path in items[start:start+48]:
                    with Image.open(path) as src:
                        img=src.convert("RGB")
                    if v>=2:
                        img=ImageEnhance.Brightness(img).enhance(rng.uniform(.82,1.17))
                        img=ImageEnhance.Color(img).enhance(rng.uniform(.73,1.22))
                        img=ImageEnhance.Contrast(img).enhance(rng.uniform(.87,1.13))
                    if v%2:
                        img=img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                    batch.append(preprocess(np.asarray(img),spec)[0])
                x=torch.from_numpy(np.stack(batch)).to(device)
                batches.append(model.backbone(x))
            features.append(torch.cat(batches))
            print("Frozen features",len(items),v+1,"/",views,flush=True)
    return torch.stack(features)


def examples(rows,manifest,split,device):
    groups=defaultdict(list)
    for r in rows:
        if r["split"]==split:
            groups[r["id"].rsplit("/",1)[0]].append(r)
    groups=list(groups.values())
    assert all(len(g)==5 for g in groups)
    paths=[resolve_image(manifest,g[0]) for g in groups]
    motions=torch.tensor([[r["motions"] for r in g] for g in groups],dtype=torch.float32,device=device)
    truth=torch.tensor([[[v if v is not None else -100 for v in r["labels"]["collision"]] for r in g] for g in groups],
                       dtype=torch.long,device=device)
    scenarios=[g[0]["scenario"] for g in groups]
    return paths, motions, truth, scenarios


def forward(head, features, motions):
    # The visual embedding is identical across the five ego states.
    count,m,n,_=motions.shape
    return head(features,motions.reshape(count,m*n,5)).view(count,m,n,3)


def evaluate(head,bank,actions,truth,scenarios,spec):
    t=spec["thresholds"]
    with torch.no_grad():
        scores=forward(head,bank[0],actions)
        p=scores.softmax(-1)
        free=(p[...,0]>=t["clear_min"]) & (p[...,1]<=t["blocked_max"]) & (p[...,2]<=t["unknown_max"])
        f=free.cpu().numpy()
        y=truth.cpu().numpy()
        nll=F.cross_entropy(scores.flatten(0,-2),truth.flatten()).item()
    def stats(mask):
        blocked=(y==1)&mask
        clear=(y==0)&mask
        return dict(blocked=int(blocked.sum()),miss=int((blocked&f).sum()),
                    clear=int(clear.sum()),refuse=int((clear&~f).sum()))
    groups={"all":stats(True)}
    for family in ("mat","course","approach","finish","passage","prior"):
        mask=np.array([(s.startswith(family+"_") if family!="prior" else
                        not s.startswith(("course_","mat_","approach_","finish_","passage_"))) for s in scenarios])[:,None,None]
        groups[family]=stats(mask)
    groups["slow"]=stats((actions[...,0].cpu().numpy()==np.float32(.08)))
    groups["straight"]=stats((actions[...,1].cpu().numpy()==0.))
    def loss(k):
        g=groups[k]
        return .55*g["miss"]/max(1,g["blocked"])+.45*g["refuse"]/max(1,g["clear"])
    score=.45*loss("all")+.20*loss("slow")+.20*loss("straight")+.15*loss("prior")
    valid=y>=0
    cm=np.bincount(y[valid]*3+scores.argmax(-1).cpu().numpy()[valid],minlength=9).reshape(3,3)
    return dict(score=score,nll=nll,groups=groups,confusion=cm.tolist())


def train(model,bank,X,Y,val,spec,config,initial):
    torch.manual_seed(config["seed"])
    head=model.collision_head
    head.load_state_dict(initial)
    opt=torch.optim.AdamW([dict(params=head.visual.parameters(),lr=config["visual_lr"]),
                           dict(params=head.scorer.parameters(),lr=config["scorer_lr"])],
                           weight_decay=.01)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,config["epochs"])
    device=bank.device
    best=float("inf")
    history=[]
    weights=torch.tensor([1.,config["weight"],1.],device=device)
    for epoch in range(1,config["epochs"]+1):
        order=torch.randperm(len(X),device=device)
        view=torch.randint(len(bank),(len(X),),device=device)
        total=torch.zeros((),device=device)
        for idx in order.split(config["batch_size"]):
            a=X[idx].clone()
            sign=1-2*(view[idx]%2)
            a[...,1]*=sign[:,None,None]
            a[...,4]*=sign[:,None,None]
            labels=Y[idx]
            logits=forward(head,bank[view[idx],idx],a)
            loss=F.cross_entropy(logits.flatten(0,-2),labels.flatten(),weight=weights)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(),3.)
            opt.step()
            total+=loss.detach()*len(idx)
        scheduler.step()
        ev=evaluate(head,*val,spec)
        entry=dict(epoch=epoch,train_loss=float(total)/len(X),validation=ev)
        history.append(entry)
        if ev["score"]<best:
            best=ev["score"]
            selected=copy.deepcopy(head.state_dict()),entry
        if epoch in (1,3) or epoch%5==0 or epoch==config["epochs"]:
            print(config["trial"],"epoch",epoch,"loss",round(entry["train_loss"],4),
                  "val",round(ev["score"],4),ev["groups"]["all"],"best",round(best,4),flush=True)
    return selected,history


def main():
    p=argparse.ArgumentParser()
    p.add_argument("archive",type=Path)
    p.add_argument("support",type=Path)
    p.add_argument("rendered",type=Path)
    p.add_argument("--name",default="refit_02768182")
    p.add_argument("--pilot-groups",type=int,default=0)
    p.add_argument("--epochs",type=int,default=75)
    p.add_argument("--views",type=int,default=4)
    args=p.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(227)
    torch.backends.cudnn.deterministic=True
    device="cuda" if torch.cuda.is_available() else "cpu"
    print("Training device",device,torch.cuda.get_device_name(0) if device=="cuda" else "",flush=True)
    model,base,spec,lock,_=team.load_reference()
    state,meta=team._read_delivery(args.archive,"collision",spec,lock)
    if file_hash(args.archive)!="02768182763aeda625ec5a1f891cb494fcb57c927174848ecc342d82dd279a84":
        raise ValueError("Unexpected starting delivery for this experiment")
    model.collision_head.load_state_dict(state,strict=True)
    assert state_hash(model.collision_head.state_dict())==meta["head_hash"]
    model.configure("collision")
    model.to(device).eval()
    root=args.support/"runs"/args.name
    out=root/"model"
    out.mkdir(parents=True)
    manifest=root/"dataset.jsonl"
    paths=[args.support/"data"/s/"dataset.jsonl" for s in ("01_starter","02_standard","extra_02768182/capture/prepared")]
    if args.pilot_groups:
        paths[-1]=args.rendered/"dataset.jsonl"
    rows=assemble(paths,manifest,spec,args.pilot_groups)
    if not args.pilot_groups:
        print("Validation of dataset",validate(manifest,spec),flush=True)
    groups=defaultdict(set)
    for r in rows:
        groups[r["image_sha256"]].add(r["split"])
    assert all(len(g)==1 for g in groups.values())
    values=metadata(manifest,spec)
    train_paths,X,Y,_=examples(rows,manifest,"train",device)
    val_paths,V,W,cases=examples(rows,manifest,"val",device)
    val=feature_bank(model,spec,val_paths,device,1,227),V,W,cases
    baseline=evaluate(model.collision_head,*val,spec)
    print("Baseline validation",baseline,flush=True)
    bank=feature_bank(model,spec,train_paths,device,args.views,227)
    best=float("inf")
    trials=[(.00032,.004,1.),(.00055,.007,.65),(.0003,.007,1.35),(.0004,.009,.40)]
    log=[]
    for trial,(visual_lr,scorer_lr,weight) in enumerate(trials):
        opts=dict(epochs=args.epochs,seed=227+trial,visual_lr=visual_lr,scorer_lr=scorer_lr,
                  weight=weight,batch_size=32,trial=trial,views=args.views)
        (weights,entry),history=train(model,bank,X,Y,val,spec,opts,state)
        log.append(dict(options=opts,selected=entry,history=history))
        write_json(out/"trials.json",log)
        if entry["validation"]["score"]<best:
            best=entry["validation"]["score"]
            selected=weights,entry,opts,history
    weights,record,config,history=selected
    model.collision_head.load_state_dict(weights)
    assert state_hash(model.backbone.state_dict())==lock["backbone_hash"]
    assert state_hash(model.collision_head.state_dict())!=meta["head_hash"]
    if args.pilot_groups:
        print("Pilot only",record,flush=True)
        return
    print("Selected",config,record,flush=True)
    write_json(out/"run.json",dict(config,task="collision",device=device,learning_rate=config["visual_lr"],
        weight_decay=.01,resume_head=args.archive.name,initial_head_hash=meta["head_hash"],
        source_delivery_sha256=file_hash(args.archive),bn_statistics="frozen_in_all_modes",baseline=baseline))
    write_json(out/"history.json",history)
    write_json(root/"complete.json",dict(sources=values["provenance"]["sources"],balanced=dict(score=best,
        epoch=record["epoch"]),paired_epochs=0))
    g=record["validation"]["groups"]["all"]
    metrics=dict(confusion_true_by_pred=record["validation"]["confusion"],blocked_count=g["blocked"],
                 blocked_to_clear_count=g["miss"],blocked_to_clear_rate=g["miss"]/g["blocked"],
                 clear_count=g["clear"],false_stop_rate=g["refuse"]/g["clear"],
                 unknown_count=0,unknown_to_clear_rate=None)
    save_checkpoint(out/"balanced.pt",model,spec,"collision",source_backbone_hash=lock["backbone_hash"],
        trained_tasks=["collision"],initialization=meta["initialization"],metrics=dict(collision=metrics),
        epoch=record["epoch"],thresholds=spec["thresholds"],dataset_version=values["dataset_version"],
        split_version=values["split_version"],deployment_ready=False,smoke_limited=False,initial_head_hash=meta["head_hash"])


if __name__=="__main__":
    main()
