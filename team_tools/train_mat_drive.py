"""Train a small turn head on visible, connected outer ink. Real failure recordings are held out."""
import argparse
from pathlib import Path
import sys
import numpy as np
import cv2
import torch
from torch import nn
from torch.nn import functional as F
from PIL import Image
from field_recordings import ROOT, load, save, sha
sys.path.insert(0, str(ROOT / "virtual_track"))
from field_trials import MatCamera, PathArc, Inference
from image_follow_data import PRIOR, EDGE, OUTPUT, light, background
from train_image_follow import ImageRoad, normalize
from image_follow_mix import MixedPreview


class MaskTurn(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Flatten(), nn.Linear(2*14*14, 32), nn.ReLU(), nn.Linear(32, 1), nn.Tanh())

    def forward(self, grid):
        return self.layers(grid)


class ExportRoad(nn.Module):
    def __init__(self, original, student, ensemble):
        super().__init__()
        self.original, self.student, self.ensemble = original, student, ensemble

    def forward(self, rgb):
        logits = self.original.decode(self.original.encode(rgb))
        grid = F.avg_pool2d(logits.softmax(1)[:, 1:], 4)
        turn = self.student(grid)
        if self.ensemble:
            preview = self.original.preview(F.avg_pool2d(rgb, 8))
            agree = torch.abs(turn - preview) < .45
            # Preserve the validated full-image preview at disagreements, especially at forks.
            turn = torch.where(agree, .20*turn + .80*preview, preview)
        return logits, turn


def visible_center(mask, rgb, row, prior):
    keep = mask[row] == 1
    edges = np.flatnonzero(np.diff(np.r_[False, keep, False].astype(np.int8)))
    bands = []
    for a,b in edges.reshape(-1,2):
        if not 3 <= b-a <= 58 or a < 2 or b > 222:
            continue
        tone = rgb[row, a:b].mean()
        if max(rgb[row, max(0,a-7):a].mean(), rgb[row, b:min(224,b+7)].mean()) - tone < 11:
            continue
        bands.append((a+b-1)/2)
    if not bands or (prior is None and len(bands) != 1):
        return None
    return min(bands, key=lambda x: abs(x-(112 if prior is None else prior)))


def targets(rgb, ink, prior_turn, old):
    near = visible_center(ink,rgb,200,None)
    if near is None:
        return None
    mid = visible_center(ink,rgb,150,near)
    if mid is None or abs(mid-near)>80:
        return None
    far = visible_center(ink,rgb,100,mid)
    points, confidence, road = old
    agree = road.item() > .4055 and min(confidence[0,:2]) > .4055 and max(abs(points[0,0,0]-near),abs(points[0,1,0]-mid)) < 8
    # Only the geometric annotations supervise corrections. A matching legacy head supplies a small soft target.
    if agree:
        near = .9*near + .1*float(points[0,0,0])
    lateral = (112-near)/112
    tangent = (near-mid)/50
    exit_slope = tangent if far is None else (mid-far)/50
    visible = np.clip(.8*lateral + .95*tangent + .38*exit_slope,-1,1)
    weight = np.clip((abs(lateral)-.15)*1.4 + .75*abs(exit_slope),.15,.95)
    return float((1-weight)*prior_turn + weight*visible), bool(agree)


def run(out):
    from field_recordings import sha
    cv2.setNumThreads(1)
    torch.manual_seed(251125)
    if not torch.cuda.is_available():
        raise RuntimeError("GPU training requires CUDA")
    device = torch.device("cuda")
    source=OUTPUT/"model"
    ckpt=torch.load(EDGE/"models/road_following.pt",map_location="cpu",weights_only=False)
    parent=ImageRoad(ckpt)
    parent.preview=MixedPreview(.38)
    parent.load_state_dict(torch.load(source/"road_following_auto.pt",map_location="cpu",weights_only=True)["model_state"])
    parent=parent.to(device).eval().requires_grad_(False)
    legacy=Inference(EDGE/"models/road_field_fp32.onnx")
    sim=MatCamera(load(PRIOR))
    route=PathArc(sim.layout["outer_points"],True)
    data=out/"supplement"
    data.mkdir(parents=True,exist_ok=True)
    records=[]
    pools={k:[[],[]] for k in ("train","val","test")}
    stats={"legacy_agreed":0,"ambiguous_or_absent":0}
    def process(images,masks,rows):
        x=torch.from_numpy(normalize(np.stack(images))).to(device)
        with torch.no_grad():
            logits,preview=parent(x)
            features=F.avg_pool2d(logits.softmax(1)[:,1:],4).cpu().numpy()
        for i,(img,mask,row) in enumerate(zip(images,masks,rows)):
            label=targets(img,mask,float(preview[i].item()),legacy(img))
            if label:
                y,agree=label
                pools[row["split"]][0].append(features[i])
                pools[row["split"]][1].append(y)
                stats["legacy_agreed"]+=int(agree)
                row.update(target=y,legacy_agreed=agree)
            else:
                stats["ambiguous_or_absent"]+=1
            records.append(row)

    for session in range(64):
        seed=26012500+session
        rng=np.random.default_rng(seed)
        split="test" if session%8==7 else "val" if session%8==6 else "train"
        folder=data/str(seed)
        folder.mkdir(exist_ok=True)
        sign=1 if (session//8 + session//2)%2 else -1
        style=("normal","glare","shadow","combined")[(session//8 + session)%4]
        start=rng.uniform(0,route.length)
        side=rng.uniform(-.067,.067)
        rotation=rng.uniform(-.65,.65)
        images,masks,rows=[],[],[]
        for i in range(24):
            s=start+sign*i*.005
            tangent=sign*route.tangent(s,.025)
            point=route.at(s) + (side + .007*np.sin(i/5))*np.array([-tangent[1],tangent[0]])
            pose=[*point,float(np.arctan2(tangent[1],tangent[0])+rotation)]
            rgb,mask=sim.render(pose)
            if i==23 and session%3==0:
                rgb=background(("print","shadow","blank")[(session//3)%3],rng)
                mask.fill(0)
            if style != "normal":
                rgb=light(rgb,style,rng)
            image=str(seed)+"/%03d.png"%i
            truth=str(seed)+"/%03d_mask.png"%i
            Image.fromarray(rgb).save(data/image)
            Image.fromarray(mask).save(data/truth)
            images.append(rgb);masks.append(mask);rows.append(dict(session=str(seed),seed=seed,split=split,image=image,mask=truth,pose=pose,direction=sign,lighting=style,source="new"))
        process(images,masks,rows)
    existing=OUTPUT/"dataset"
    oldrows=[x for x in load(existing/"dataset.json")["rows"] if x["source"]=="mat" and x["split"] in ("train","val")]
    for offset in range(0,len(oldrows),24*5):
        chunk=oldrows[offset:offset+24*5:5]
        process([np.asarray(Image.open(existing/q["image"]).convert("RGB")) for q in chunk],
                [np.asarray(Image.open(existing/q["mask"])) for q in chunk],
                [dict(session=q["session"],image=q["image"],mask=q["mask"],split=q["split"],source="previous") for q in chunk])
    for split in pools:
        new=[r for r in records if r["source"]=="new" and r["split"]==split]
        if {r["direction"] for r in new}!={-1,1}: raise ValueError("Missing travel direction in "+split)
    save(data/"manifest.json",dict(previous_root=str(existing),sessions_disjoint=True,real_driving_used=False,rows=records))
    ds={k:(torch.tensor(np.array(a),device=device),torch.tensor(b,device=device).reshape(-1,1)) for k,(a,b) in pools.items()}
    student=MaskTurn().to(device)
    opt=torch.optim.AdamW(student.parameters(),lr=.002)
    best=None
    for epoch in range(60):
        for idx in torch.randperm(len(ds["train"][0]),device=device).split(64):
            loss=F.smooth_l1_loss(student(ds["train"][0][idx]),ds["train"][1][idx],beta=.15)
            opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():
            val=(student(ds["val"][0])-ds["val"][1]).abs().mean().item()
            if best is None or val<best[0]:
                best=(val,epoch,{k:v.detach().cpu().clone() for k,v in student.state_dict().items()})
    student.load_state_dict(best[2]);student.eval()
    test=(student(ds["test"][0])-ds["test"][1]).abs().mean().item()
    report=dict(device=torch.cuda.get_device_name(0),scored={k:len(a) for k,(a,b) in ds.items()},new_images=1536,validation_mae=best[0],epoch=best[1],test_turn_mae=test,**stats)
    rgb=np.stack([np.asarray(Image.open(data/q["image"]).convert("RGB")) for q in records if q["source"]=="new" and q["split"]=="val"][:6])
    x=torch.tensor(normalize(rgb)).to(device)
    for ensemble,name in [(False,"student"),(True,"ensemble")]:
        dest=out/name;dest.mkdir(exist_ok=True)
        model=ExportRoad(parent,student,ensemble).cpu().eval()
        x=x.cpu()
        with torch.no_grad(): expected,turn=model(x)
        torch.onnx.export(model,x[:1],str(dest/"auto_track.onnx"),input_names=["image"],output_names=["route_logits","steering"],opset_version=12,dynamo=False)
        runtime=Inference(dest/"auto_track.onnx")
        outputs=[runtime(im) for im in rgb]
        np.testing.assert_allclose(np.concatenate([v[0] for v in outputs]),expected.cpu().numpy(),rtol=.002,atol=.003)
        np.testing.assert_allclose(np.concatenate([v[1] for v in outputs]),turn.cpu().numpy(),atol=.0001)
        np.savez_compressed(dest/"mask_reference.npz",bgr=rgb[:,:,:,::-1],logits=expected.cpu().numpy(),steering=turn.cpu().numpy())
        torch.save(dict(student=best[2],parent_sha256=sha(source/"road_following_auto.pt"),ensemble=ensemble),dest/"head.pt")
    save(out/"training.json",report);print(report,flush=True)

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("out",type=Path)
    run(ap.parse_args().out)
