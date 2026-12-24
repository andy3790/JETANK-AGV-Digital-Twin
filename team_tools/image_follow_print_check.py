"""Fresh poses on the photographed purple marker: actual track absence versus a visible edge stripe."""
import argparse
from pathlib import Path
import cv2
import numpy as np
from image_follow_data import OUTPUT, PRIOR, MatCamera, light
from image_follow_trials import candidate_model, image_step
from field_recordings import load,save


def check(out,count=96,seed=61253301):
    cv2.setNumThreads(1)
    twin=MatCamera(load(PRIOR))
    center=np.mean(next(m["corners"] for m in twin.layout["markers"] if m["name"]=="purple"),axis=0)
    rng=np.random.default_rng(seed)
    model,spec=candidate_model(OUTPUT/"model")
    quota={"colored_floor":0,"visible_ink":0}
    cases=[]
    out.mkdir(parents=True,exist_ok=True)
    for i in range(15000):
        yaw=rng.uniform(-np.pi,np.pi)
        xy=center+rng.uniform(-.22,.22,2)-twin.camera["forward_offset_m"]*np.array([np.cos(yaw),np.sin(yaw)])
        rgb,mask=twin.render((*xy,yaw))
        red,g,b=rgb.astype(float).transpose(2,0,1)
        purple=((red+b-2*g)/(red+g+b+24)>.085)&(b-g>13)
        if purple[115:,:15].sum()+purple[115:,-15:].sum()<=10:
            continue
        ink=mask>0
        if not ink.any():
            group="colored_floor"
        elif ink[135:].sum()>=55 and ink[155:,:12].sum()+ink[155:,-12:].sum()>=25:
            group="visible_ink"
        else:
            continue
        if quota[group]>=count:
            continue
        style=("normal","glare","shadow","combined")[quota[group]%4]
        rgb=light(rgb,style,rng)
        step,ctl=image_step(model,spec)
        for t in (1.,1.05,1.10):
            cmd=step(rgb,t,.04)
        name="view_%05d"%i
        cv2.imwrite(str(out/(name+".png")),rgb[:,:,::-1])
        cv2.imwrite(str(out/(name+"_labels.png")),mask)
        cases.append(dict(image=name+".png",mask=name+"_labels.png",pose=[float(xy[0]),float(xy[1]),float(yaw)],group=group,
                          condition=style,ink_pixels=int(ink.sum()),moving=bool(cmd and any(cmd)),reason=ctl.cause))
        quota[group]+=1
        if min(quota.values())==count:
            break
    if min(quota.values())!=count:
        raise ValueError("Insufficient independent poses")
    report=dict(seed=seed,synthetic=True,samples=quota,false_starts=sum(r["moving"] for r in cases if r["group"]=="colored_floor"),
                visible_started=sum(r["moving"] for r in cases if r["group"]=="visible_ink"),cases=cases)
    save(out/"audit.json",report)
    print(quota,report["false_starts"],report["visible_started"],flush=True)


def replay(folder,out):
    prior=load(folder/"audit.json")
    model,spec=candidate_model(OUTPUT/"model")
    totals={"colored_floor":0,"visible_ink":0}
    for row in prior["cases"]:
        rgb=cv2.imread(str(folder/row["image"]))[:,:,::-1]
        step,_=image_step(model,spec)
        for t in (1.,1.05,1.10):
            command=step(rgb,t,.04)
        totals[row["group"]]+=int(bool(command and any(command)))
    save(out,dict(seed=prior["seed"],samples=prior["samples"],before_false_starts=prior["false_starts"],after_false_starts=totals["colored_floor"],
                  before_visible_started=prior["visible_started"],after_visible_started=totals["visible_ink"]))
    print(totals,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUTPUT/"independent_print")
    p.add_argument("--seed",type=int,default=61253301)
    p.add_argument("--replay",type=Path)
    a=p.parse_args()
    if a.replay:
        replay(a.replay,a.out)
    else:
        check(a.out,seed=a.seed)
