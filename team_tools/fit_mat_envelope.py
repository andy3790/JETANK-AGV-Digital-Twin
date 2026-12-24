"""Estimate the range of camera geometry seen on successful development drives only."""
import argparse
from pathlib import Path
import cv2
import numpy as np
from field_recordings import load,save,sha
from field_trials import MatCamera
from image_follow_data import PRIOR
from evaluate_mat_drive import command,runner,new_control,real_log
from field_recordings import timing,records
from mat_drive import descriptor


def fit(out):
    cv2.setNumThreads(1);cv2.setRNGSeed(31125)
    net=runner(out,"released");cam=MatCamera(load(PRIOR))
    clock=timing(records(real_log()))[2]
    values=[];groups=[];sources=[]
    for p in sorted((out/"simulation/dev/nominal/released").glob("lap_*.json")):
        run=load(p)
        if run["split"]!="dev" or not run["lap"] or run["wrong_branch_entries"]:
            raise ValueError("Expected successful development run")
        ctl=new_control("released",out)
        sources.append(sha(p))
        group=int(run["trial"].split("_")[1])
        for i,(t,x,y,yaw) in enumerate(run["samples"]):
            rgb,_=cam.render((x,y,yaw))
            if command(ctl,net,rgb,.39,t+clock[(run["seed"]+i)%len(clock)][1],t):
                values.append(descriptor(ctl.path,ctl.frame_turn));groups.append(group)
    def centers(v):
        return cv2.kmeans(v,128,None,(cv2.TERM_CRITERIA_MAX_ITER+cv2.TERM_CRITERIA_EPS,45,.003),1,cv2.KMEANS_PP_CENTERS)[2]
    x=np.float32(values);g=np.array(groups)
    bank=centers(x)
    valid=[]
    for outer in sorted(set(groups)):
        test=x[g==outer]
        gap=((test[:,None]-centers(x[g!=outer]))**2).sum(2).min(1)**.5
        valid.append(float(np.percentile(gap,99.9)))
    radius=float(np.ceil(max(valid)*20)/20.)
    save(out/"envelope.json",dict(centers=np.round(bank,4).tolist(),radius=radius,heldout_distance=valid,source_hashes=sources,frames=len(x)))
    print("nominal envelope",len(x),radius,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("out",type=Path);fit(p.parse_args().out)
