"""Fine-tune a v6 head on matched passages. Keep the shared backbone and thresholds fixed."""
from pathlib import Path
import argparse
import copy
import shutil
import time

from continue_head import (team, torch, np, F, read_jsonl, read_json, write_json, file_hash,
                           forward, feature_bank, examples, rebase_rows, save_manifest,
                           save_checkpoint, state_hash, metadata)

SOURCE = "53d2f5a7634f2093a1419c43e922ff6d9950e9315989351f8ed12ff2846ce36e"


def load_bank(model, spec, rows, manifest, device, views, seed):
    result = {}
    for split in ("train", "val"):
        photos, actions, y, groups = examples(rows, manifest, split, device)
        bank = feature_bank(model, spec, photos, device, views if split=="train" else 1, seed)
        result[split] = (bank, actions, y, groups)
    return result


def join(left, right):
    a, b, c, d = left
    x, y, z, w = right
    return torch.cat((a,x),1), torch.cat((b,y)), torch.cat((c,z)), d+w


def motion_masks(motions):
    slow = torch.isclose(motions[...,0], motions.new_tensor(.08))
    straight = (motions[...,1] == 0)
    aligned = (motions[...,4] == 0)
    return slow, straight, aligned


@torch.no_grad()
def assess(head, val, spec):
    bank, actions, truth, names = val
    logits = forward(head, bank[0], actions)
    p = logits.softmax(-1)
    t = spec["thresholds"]
    go = ((p[...,0] >= t["clear_min"]) & (p[...,1] <= t["blocked_max"])
          & (p[...,2] <= t["unknown_max"]))
    slow, straight, aligned = motion_masks(actions)
    def mask(*prefix):
        return torch.tensor([s.startswith(prefix) for s in names], device=go.device)[:,None,None]
    gates = mask("corridor_", "entry_", "merge_")
    road = ~gates & ~mask("passage_", "approach_gap", "course_gap")
    direct = straight & aligned
    groups = {
        "all": True, "prior": ~gates, "other": road, "corridor": gates,
        "center": gates & direct & slow,
        "fast": gates & direct & ~slow,
        "unsafe_turns": gates & ~straight,
        "travel": mask("corridor_normal","corridor_change","corridor_wide",
                       "entry_normal","entry_change","entry_wide") & direct & slow,
        "tight": mask("corridor_tight","corridor_boxes","corridor_wall","corridor_center",
                      "entry_tight","entry_wall") & slow,
    }
    if any(n.startswith("merge_") for n in names):
        groups["paint"] = mask("merge_open","merge_print") & slow & (actions[...,1].abs()<.41)
        groups["real_object"] = mask("merge_solid") & slow
    stats = {}
    for k, selected in groups.items():
        blocked = (truth==1) & selected
        clear = (truth==0) & selected
        stats[k] = dict(miss=int((go & blocked).sum()),blocked=int(blocked.sum()),
                        refused=int((~go & clear).sum()),clear=int(clear.sum()))
    straight_safe = groups["travel"] & (truth == 0)
    stats["uncertain"] = float(((p[...,0] < .98) & straight_safe).sum()/straight_safe.sum())
    valid = truth>=0
    cm = torch.bincount(3*truth[valid]+logits.argmax(-1)[valid],minlength=9)
    return dict(groups=stats,confusion=cm.view(3,3).cpu().tolist())


def rate(s,k,error):
    return s[k][error] / max(1,s[k]["blocked" if error=="miss" else "clear"])


def objective(stats, initial, margin=False):
    def cost(k, safety):
        return safety*rate(stats,k,"miss")+(1-safety)*rate(stats,k,"refused")
    # Do not buy an easier passage by turning general hazard rejection down.
    loss = (.22*cost("prior",.68) + .19*cost("corridor",.72)
            + .20*cost("center",.54) + .10*cost("fast",.65)
            + .11*cost("tight",.87) + .18*rate(stats,"travel","refused"))
    for k, metric, slack, weight in (("other","miss",.003,2.0),("other","refused",.006,.55),
                                     ("prior","miss",.003,1.0)):
        loss += weight*max(0., rate(stats,k,metric)-rate(initial,k,metric)-slack)
    if "paint" in stats:
        loss += .22*rate(stats,"paint","refused")+.19*rate(stats,"real_object","miss")
        loss += .09*rate(stats,"unsafe_turns","miss")
    return loss + (.12 * stats["uncertain"] if margin else 0.)


def fit(model, initial, train, val, spec, baseline, cfg):
    head = model.collision_head
    head.load_state_dict(initial)
    bank, actions, truth, names = train
    device=actions.device
    torch.manual_seed(cfg["seed"])
    gate = torch.tensor([s.startswith(("corridor_","entry_","merge_")) for s in names],device=device)
    merge = torch.tensor([s.startswith("merge_") for s in names],device=device)
    assert gate.any() and (~gate).any()
    optimizer = torch.optim.AdamW([dict(params=head.visual.parameters(),lr=cfg["visual_lr"]),
                                   dict(params=head.scorer.parameters(),lr=cfg["scorer_lr"])],
                                  weight_decay=.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,cfg["epochs"])
    teacher = copy.deepcopy(head).eval().requires_grad_(False)
    best, history = float("inf"), []
    for epoch in range(1, cfg["epochs"]+1):
        order = torch.randperm(len(actions),device=device)
        view = torch.randint(len(bank),(len(actions),),device=device)
        total = torch.zeros((),device=device)
        for ids in order.split(cfg["batch_size"]):
            a = actions[ids].clone()
            sign = 1-2*(view[ids]%2)
            a[...,1] *= sign[:,None,None]
            a[...,4] *= sign[:,None,None]
            y = truth[ids]
            x = bank[view[ids],ids]
            logits = forward(head,x,a)
            ce = F.cross_entropy(logits.flatten(0,-2),y.flatten(),reduction="none").reshape_as(y)
            slow, straight, aligned = motion_masks(a)
            direct = aligned & straight
            # Emphasize the actual straight commands in both directions of the
            # decision, including the blocked examples at smaller clearances.
            w = 1. + direct.float()*(1.+slow.float())*cfg["straight_weight"]
            w *= torch.where(y==1,cfg["blocked_weight"],1.)
            gate_loss = (ce*w).mean((1,2))
            if cfg["margin"]:
                # Train a confidence margin for truly clear straight motion.
                # This changes the training loss only. The standard live decision
                # still independently requires clear, blocked and unknown checks.
                gap = logits[...,0] - torch.logsumexp(logits[...,1:],dim=-1)
                support = direct & slow
                confident = torch.where(y==0, F.softplus(cfg["margin"]-gap),
                                         F.softplus(1.5+gap))
                gate_loss += cfg["boost"]*(confident*support*(y>=0)).mean((1,2))
            if cfg.get("turn_weight",0):
                # A gentle turn swings the front corner outward. Emphasize
                # observed contacts on those turns, not a width-based veto.
                shallow = slow & (a[...,1].abs()>0) & (a[...,1].abs()<.3)
                gate_loss += cfg["turn_weight"] * (F.softplus(gap+.6) * (shallow & (y==1))).mean((1,2))
            if cfg.get("merge"):
                # Finish paint or a real obstacle may be present through a bend.
                # Use every clear low-speed steering direction, not just straight.
                steer = slow & (a[...,1].abs()<.41) & (y>=0)
                marked = torch.where(y==0,F.softplus(5.-gap),F.softplus(2.+gap))
                gate_loss += merge[ids]*5.*(marked*steer).mean((1,2))
            temp = 2.
            ref = forward(teacher,x,a)
            soft = F.kl_div((logits/temp).log_softmax(-1),(ref/temp).softmax(-1),
                            reduction="none").sum(-1)*(temp**2)
            # Untouched training images anchor previous behavior, including
            # partial occlusions, forks, flat paint and single objects.
            anchor = (soft*(y>=0)).mean((1,2))*cfg["distill"] + .40*ce.mean((1,2))
            loss = torch.where(gate[ids],gate_loss,anchor).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(),3.)
            optimizer.step()
            total += loss.detach()*len(ids)
        sched.step()
        record = assess(head,val,spec)
        score = objective(record["groups"],baseline["groups"],cfg["margin"]>0)
        row = dict(epoch=epoch,train_loss=float(total)/len(actions),validation=record,score=score)
        history.append(row)
        if score<best:
            best=score
            selected=copy.deepcopy(head.state_dict()),row
        if epoch==1 or epoch%5==0:
            g=record["groups"]
            print(cfg["trial"],epoch,round(score,5),g["center"],g["prior"],"best",round(best,5),flush=True)
    return selected, history


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source",type=Path,help="clearance_02768182 run containing model/balanced.pt")
    parser.add_argument("root",type=Path,help="Contains dataset and support/data from previous kit")
    parser.add_argument("--epochs",type=int,default=40)
    parser.add_argument("--views",type=int,default=4)
    parser.add_argument("--name",default="gap_v6")
    parser.add_argument("--entry",action="store_true",help="Include close-up approaches and a straight-motion confidence loss")
    parser.add_argument("--turns",action="store_true",help="Give additional weight to shallow-turn contacts")
    parser.add_argument("--merge",action="store_true",help="Include marked exits as well as gate-entry pairs")
    parser.add_argument("--wait",type=int,default=0)
    args=parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(809)
    torch.backends.cudnn.deterministic=True
    device="cuda" if torch.cuda.is_available() else "cpu"
    cp=args.source/"model/balanced.pt"
    model,rec,spec,lock=team._head(cp)
    start=state_hash(model.collision_head.state_dict())
    if start!=SOURCE:
        raise ValueError("Expected the verified second-stage checkpoint")
    model.configure("collision")
    model.to(device).eval()
    initial=copy.deepcopy(model.collision_head.state_dict())
    previous=args.source/"dataset.jsonl"
    old=metadata(previous,spec)
    assert old["dataset_version"]==rec["dataset_version"]
    support=args.root/"support"
    base_rows=read_jsonl(previous)
    assert {r["split"] for r in base_rows}=={"train","val","test"}
    print("Warm start",device,start,flush=True)
    replay=load_bank(model,spec,base_rows,previous,device,args.views,809)
    deadline=time.monotonic()+args.wait
    raw=args.root/"dataset"
    while not (raw/"dataset.meta.json").exists():
        if time.monotonic()>deadline:
            raise TimeoutError("Finish labelling the corridor data")
        time.sleep(2)
    extra=support/"data/extra_corridor"
    if not (extra/"ready.json").exists():
        target=extra/"capture/prepared"
        target.mkdir(parents=True,exist_ok=True)
        for name in ("dataset.jsonl","dataset.meta.json"):
            shutil.copyfile(raw/name,target/name)
        shutil.copytree(raw/"images",target/"images",dirs_exist_ok=True)
        write_json(extra/"ready.json",dict(seed=9622810,count=len(read_jsonl(target/"dataset.jsonl"))//5))
    current=extra/"capture/prepared/dataset.jsonl"
    metadata(current,spec)
    new_rows=read_jsonl(current)
    assert {r["split"] for r in new_rows}=={"train","val"}
    assert args.merge == any(r["scenario"].startswith("merge_") for r in new_rows)
    if args.merge and not (args.entry and args.turns):
        raise ValueError("Use --entry --turns with --merge")
    assert args.entry == any(r["scenario"].startswith("entry_") for r in new_rows)
    assert not {r["image_sha256"] for r in base_rows} & {r["image_sha256"] for r in new_rows}
    root=support/"runs"/args.name
    out=root/"model"
    out.mkdir(parents=True,exist_ok=True)
    if (out/"balanced.pt").exists() or (out/"trials.json").exists():
        raise FileExistsError("Use a new run name for another training run")
    manifest=root/"dataset.jsonl"
    sources=old["provenance"]["sources"] + [str(current.relative_to(support))]
    rows=list(base_rows)
    # The replay images live under the new support root inside the portable kit.
    assert previous.parent.parent.parent.name == support.name
    assert all((manifest.parent/r["image"]).resolve().is_relative_to(support.resolve()) for r in base_rows)
    rows.extend(rebase_rows(new_rows,current,manifest))
    if manifest.is_file():
        if read_jsonl(manifest)!=rows:
            raise ValueError("A different manifest already exists")
    else:
        save_manifest(manifest,rows,spec,dict(sources=sources,training="corridor continuation"))
    meta=metadata(manifest,spec)
    del rows,base_rows
    extra_bank=load_bank(model,spec,new_rows,manifest,device,args.views,810)
    train=join(replay["train"],extra_bank["train"])
    val=join(replay["val"],extra_bank["val"])
    del replay,extra_bank
    baseline=assess(model.collision_head,val,spec)
    print("Initial",baseline,flush=True)
    trials=[(.00012,.0017,4.,1.0,1.),(.00025,.0035,7.,1.20,1.7),
            (.00015,.0045,10.,.87,2.4),(.00008,.0025,9.,1.12,.65)]
    if args.entry:
        trials=[(.00016,.004,6.,1.1,2.0),(.00012,.0045,5.,1.15,3.5),
                (.00009,.005,4.,1.2,3.),(.00018,.0035,8.,1.1,4.)]
    if args.turns:
        assert args.entry
        trials=[(.00012,.0065,6.,1.25,4.),(.00009,.0075,5.,1.15,5.),
                (.00017,.0055,6.,1.25,3.),(.00012,.008,5.,1.15,4.5)]
    if args.merge:
        trials=[(.00013,.0065,6.,1.1,3.0),(.00012,.008,5.,1.15,4.5),
                (.00015,.0055,6.,1.12,3.5),(.00009,.0075,6.,1.05,4.)]
    log=[]
    best=float("inf")
    for i,(v,s,w,c,d) in enumerate(trials):
        margin,boost = [(4.5,24.),(5.5,48.),(6.,85.),(4.,36.)][i] if args.entry else (0.,0.)
        turn_weight=0.
        if args.turns:
            margin,boost,turn_weight=[(4.5,30.,6.),(5.,42.,10.),(4.5,35.,14.),(5.,48.,6.)][i]
        if args.merge:
            margin,boost,turn_weight=[(5.,46.,3.),(5.5,57.,5.),(5.5,60.,6.),(6.,65.,4.)][i]
        cfg=dict(merge=args.merge,turn_weight=turn_weight,margin=margin,boost=boost,visual_lr=v,scorer_lr=s,straight_weight=w,blocked_weight=c,distill=d,
                 epochs=args.epochs,batch_size=48,seed=192+i,trial=i,views=args.views)
        (weights,row),history=fit(model,initial,train,val,spec,baseline,cfg)
        log.append(dict(config=cfg,selected=row,history=history))
        write_json(out/"trials.json",log)
        if row["score"]<best:
            best=row["score"]
            selected=weights,row,cfg,history
    weights,row,cfg,history=selected
    assert best < objective(baseline["groups"],baseline["groups"],args.entry)
    model.collision_head.load_state_dict(weights)
    assert state_hash(model.backbone.state_dict())==lock["backbone_hash"]
    g=row["validation"]["groups"]["all"]
    metrics=dict(confusion_true_by_pred=row["validation"]["confusion"],blocked_count=g["blocked"],
                 blocked_to_clear_count=g["miss"],blocked_to_clear_rate=g["miss"]/g["blocked"],
                 clear_count=g["clear"],false_stop_rate=g["refused"]/g["clear"],
                 unknown_count=0,unknown_to_clear_rate=None)
    write_json(out/"run.json",dict(cfg,task="collision",device=device,learning_rate=cfg["visual_lr"],
        weight_decay=.01,resume_head=args.source.name,initial_head_hash=start,
        source_checkpoint_sha256=file_hash(cp),bn_statistics="frozen_in_all_modes",baseline=baseline))
    write_json(out/"history.json",history)
    save_checkpoint(out/"balanced.pt",model,spec,"collision",source_backbone_hash=lock["backbone_hash"],
        trained_tasks=["collision"],initialization=rec["initialization"],metrics=dict(collision=metrics),
        epoch=row["epoch"],thresholds=spec["thresholds"],dataset_version=meta["dataset_version"],
        split_version=meta["split_version"],deployment_ready=False,smoke_limited=False,initial_head_hash=start)
    write_json(root/"complete.json",dict(sources=sources,balanced=dict(score=best,epoch=row["epoch"]),paired_epochs=0))
    print("Selected",cfg,row,flush=True)


if __name__=="__main__":
    main()
