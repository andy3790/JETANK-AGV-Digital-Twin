"""Fit a localized correction to the RGB steering reference at the red-side junction bend."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from train_yellow_servo import Net
from yellow_teacher import Teacher
from yellow_recovery import RecoveryTeacher
from junction_control import features


def fit(a):
    torch.manual_seed(9184)
    root=Path(__file__).resolve().parents[1]
    with np.load(a.reference) as archive:
        teachers=[RecoveryTeacher(archive[k],k) for k in ("fwd","rev")]
        revised=[]
        for t in teachers:
            p=t.target.p
            s=np.array([t.source.nearest(q)[0] for q in p])
            # The traced red-side curve changes tangent abruptly just beyond the fork.
            # Bias its finite-radius steering reference outwards before the bend.
            knots=t.source.nearest(t.branch.p[-1])[0]
            center=knots+.059
            tan=t.source.tangent(s,.034)
            normal=np.column_stack((-tan[:,1],tan[:,0]))
            offset=-.012*np.exp(-.5*((s-center)/.055)**2)
            revised.append(Teacher(p+normal*offset[:,None]))
    with np.load(a.base) as f:weights={k:f[k] for k in f.files}
    net=Net().cuda().eval()
    state=net.state_dict()
    for l in ("c1","c2","fc","out"):
        for n,suffix in ((".weight","_w"),(".bias","_b")):
            state[l+n]=torch.from_numpy(weights[l+suffix]).reshape(state[l+n].shape)
    net.load_state_dict(state)
    sets={}
    for split in ("train","val"):
        tensors=[[],[],[],[]]
        for f in sorted(a.data.glob("*/session.json")):
            if json.loads(f.read_text())['split']!=split:continue
            with np.load(f.parent/'frames.npz') as z:
                x=torch.from_numpy(features(z['grid'])).cuda()
                rev=z['reverse'];poses=z['poses']
            with torch.no_grad():
                h=net.fc(net.c2(net.c1(x).relu()).relu().flatten(1)).relu()
            target=np.zeros(len(x),np.float32);gate=np.zeros(len(x),np.float32)
            for i,t in enumerate(teachers):
                m=rev==i
                if not m.any():continue
                old,w=t.labels(poses[m]);s,e,_=t.closest(t.source,poses[m])
                zone=np.clip((.180-np.abs(s-center))/.045,0.,1.)*np.clip((.10-e)/.035,0.,1.)*(1.-w)
                diff=revised[i].observe(poses[m])[:,0]-t.outer.observe(poses[m])[:,0]
                target[m]=np.clip(diff,-.65,.65)*zone;gate[m]=zone
            for bucket,value in zip(tensors,(h,torch.from_numpy(rev).cuda(),torch.from_numpy(target).cuda(),torch.from_numpy(gate).cuda())):bucket.append(value)
        sets[split]=[torch.cat(t) for t in tensors]
    variable=nn.Sequential(nn.Linear(160,40),nn.ReLU(),nn.Linear(40,4)).cuda()
    opt=torch.optim.AdamW(variable.parameters(),lr=.0018,weight_decay=.02);best=None
    for epoch in range(40):
        data=sets["train"]
        for idx in torch.randperm(len(data[0]),device="cuda").split(192):
            h,d,target,g=[t[idx] for t in data]
            z=variable(h+torch.randn_like(h)*.04).reshape(-1,2,2)[torch.arange(len(h)),d]
            loss=(F.smooth_l1_loss(z[:,0],target,reduction="none",beta=.09)*(1+5*g)).mean()+.40*F.binary_cross_entropy_with_logits(z[:,1],g)
            opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():
            h,d,t,g=sets["val"];z=variable(h).reshape(-1,2,2)[torch.arange(len(h)),d]
            applied=z[:,0].clamp(-.55,.55)*((z[:,1].sigmoid()-.50)/.36).clamp(0,1)
            score=float(((t-applied).abs()*(1+5*g)).mean())
            if best is None or score<best[0]:
                best=(score,{k:v.cpu().numpy().copy() for k,v in variable.state_dict().items()},epoch+1,
                      float((t-applied).abs()[g>.70].mean()),float(applied.abs()[g<.1].mean()))
    weights.update(corner_first=best[1]['0.weight'],corner_bias=best[1]['0.bias'],corner_out=best[1]['2.weight'],corner_out_bias=best[1]['2.bias'])
    a.out.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(a.out/'junction_servo.npz',**weights)
    (a.out/'residual.json').write_text(json.dumps(dict(epoch=best[2],validation_zone_mae=best[3],outside_zone_mean_turn_change=best[4],source=str(a.base.name)),indent=1))
    print(best[0],best[2:])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for key in ("data","reference","base","out"):p.add_argument(key,type=Path)
    fit(p.parse_args())
