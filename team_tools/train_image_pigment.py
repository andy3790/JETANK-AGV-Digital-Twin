"""Learn a conservative printed-purple pigment veto from known mat polygons and labelled ink on CUDA."""
from pathlib import Path
import cv2
import numpy as np
import torch
from torch.nn import functional as F
from image_follow_data import OUTPUT, PRIOR, MatCamera
from field_recordings import load, save


def features(pixels):
    b,g,r=pixels.astype(np.float32).T
    return np.stack(((b-g)/(g+16),(r-g)/(g+16),(b-r)/(r+16)),axis=1)


def extract(split,rows,twin,rng):
    pts=next(r["corners"] for r in twin.layout["markers"] if r["name"]=="purple")
    groups=[[],[]]
    for r in rows:
        if r["split"]!=split:
            continue
        im=cv2.imread(str(OUTPUT/"dataset"/r["image"]))
        label=cv2.imread(str(OUTPUT/"dataset"/r["mask"]),0)
        black=cv2.erode(((label==1)|(label==2)).astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)
        zones=[black]
        if r["source"]=="mat" and not r.get("negative"):
            x,y,h=r["pose"]
            gx=x+np.cos(h)*twin.forward-np.sin(h)*twin.left
            gy=y+np.sin(h)*twin.forward+np.cos(h)*twin.left
            sides=[(b[0]-a[0])*(gy-a[1])-(b[1]-a[1])*(gx-a[0]) for a,b in zip(pts,pts[1:]+pts[:1])]
            inside=(np.all(np.asarray(sides)>0,axis=0)|np.all(np.asarray(sides)<0,axis=0))&(label==0)&twin.ground
            # Pure marker interior. The approximate printed polygon includes a white margin.
            dark=(im.max(2)<200)&(im[:,:,0]>im[:,:,1].astype(float)+8)
            zones.append(cv2.erode((inside&dark).astype(np.uint8),np.ones((5,5),np.uint8)).astype(bool))
        for index,zone in enumerate(zones):
            pixels=im[zone]
            if len(pixels)>7:
                groups[index].append(features(pixels[rng.choice(len(pixels),min(64,len(pixels)),replace=False)]))
    return [np.concatenate(g) for g in groups]


def fit(out):
    rows=load(OUTPUT/"dataset/dataset.json")["rows"]
    twin=MatCamera(load(PRIOR))
    rng=np.random.default_rng(25112599)
    train=extract("train",rows,twin,rng)
    val=extract("val",rows,twin,rng)
    torch.manual_seed(25112599)
    # Balanced logistic regression. The guard acts only on positively identified purple pigment.
    xx=[torch.tensor(x,device="cuda") for x in train]
    w=torch.zeros(3,device="cuda",requires_grad=True)
    bias=torch.zeros(1,device="cuda",requires_grad=True)
    opt=torch.optim.Adam([w,bias],lr=.09)
    for _ in range(1400):
        a,b=[v[torch.randint(len(v),(2048,),device="cuda")] for v in xx]
        loss=F.softplus(a@w+bias).mean()+F.softplus(-(b@w+bias)).mean()+.00003*w.square().sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    weight=w.detach().cpu().numpy()
    intercept=float(bias.item())
    score=lambda x:x@weight+intercept
    # At least 99.5% of labelled validation ink pixels must survive the colour-only test.
    cutoff=float(np.quantile(score(val[0]),.995))
    artifact=dict(weights=weight.tolist(),bias=intercept,cutoff=cutoff,training=[len(x) for x in train],
                  validation=[len(x) for x in val],ink_kept=float(np.mean(score(val[0])<=cutoff)),
                  printed_purple_detected=float(np.mean(score(val[1])>cutoff)),gpu=torch.cuda.get_device_name(),seed=25112599)
    save(out,artifact)
    print(artifact,flush=True)


if __name__=="__main__":
    fit(OUTPUT/"pigment_fit.json")
