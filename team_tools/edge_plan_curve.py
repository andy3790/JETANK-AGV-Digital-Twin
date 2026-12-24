"""Fit a forward-drive path to an observed stripe while keeping the near camera row in view."""
import argparse
import json
import math
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from edge_teaching_map import periodic_smooth,resample
from jetank_ml.camera import pixels_to_ground


def optimize(center,cam,width,teaching=None,inner_weight=.035,outset=0.):
    torch.set_num_threads(1)
    n=224
    c=resample(periodic_smooth(resample(center,n),2),n)
    tangent=np.roll(c,-1,axis=0)-np.roll(c,1,axis=0);tangent/=np.linalg.norm(tangent,axis=1,keepdims=True)
    normal=np.stack((-tangent[:,1],tangent[:,0]),1)
    area=np.sum(c[:,0]*np.roll(c[:,1],-1)-c[:,1]*np.roll(c[:,0],-1))
    signed=float(np.sign(area))
    T=lambda x:torch.tensor(x,dtype=torch.float64)
    C,N,S=T(c),T(normal),T(center)
    # Route coordinates are the camera/odometry reconstruction in the teaching frame.
    # Consecutive samples of its outgoing arc identify the predicted near-row crossing.
    idx=np.round(np.arange(n)*len(center)/n).astype(int)
    ahead=S[(idx[:,None]+np.arange(1,65)[None,:])%len(center)]
    phase=2*math.pi*np.arange(n)/n
    B=T(np.stack([np.ones(n)]+[fn(phase*k) for k in range(1,22) for fn in (np.sin,np.cos)],axis=1))
    # Fit a band-limited trajectory directly in the plane. This avoids carrying
    # small photographed stripe-edge irregularities into commanded curvature.
    init=c
    if teaching is not None:
        ray=teaching[None,:,:]-c[:,None,:]
        along=(ray*tangent[:,None,:]).sum(2)
        idx=np.argmin(np.linalg.norm(ray,axis=2)+2.*np.abs(along),axis=1)
        init=c+normal*np.clip((ray[np.arange(n),idx]*normal).sum(1),-.055,.055)[:,None]
    coeff=torch.tensor(np.linalg.lstsq(B.numpy(),init,rcond=None)[0],dtype=torch.float64,requires_grad=True)
    bounds=T(pixels_to_ground([[width,200.5],[224.-width,200.5]],cam))
    seg=ahead[:,1:]-ahead[:,:-1];seg_square=(seg*seg).sum(2).clamp_min(1e-12)
    unit=seg/seg_square.sqrt()[:,:,None]
    ns=torch.stack((-unit[:,:,1],unit[:,:,0]),dim=2)
    def side_distance(points):
        vec=points[:,None,:]-ahead[:,:-1]
        t=((vec*seg).sum(2)/seg_square).clamp(0,1)
        diff=vec-t[:,:,None]*seg
        pick=diff.square().sum(2).argmin(1)
        ii=torch.arange(n)
        return (diff[ii,pick]*ns[ii,pick]).sum(1)
    tf=T(cam["body_from_camera_opencv"]);dist=cam["distortion"]
    def properties():
        p=B@coeff
        d=((p-C)*N).sum(1)
        grad=p.roll(-1,0)-p.roll(1,0);ds=grad.norm(dim=1)/2
        h=grad/grad.norm(dim=1,keepdim=True)
        yaw=torch.atan2(h[:,1],h[:,0]);next_h=h.roll(-1,0)
        k=torch.atan2(h[:,0]*next_h[:,1]-h[:,1]*next_h[:,0],(h*next_h).sum(1))/(p.roll(-1,0)-p).norm(dim=1)
        delta=ahead-p[:,None,:]
        local=torch.stack(((delta*h[:,None,:]).sum(2),delta[:,:,1]*h[:,None,0]-delta[:,:,0]*h[:,None,1],
                           torch.full_like(delta[:,:,0],cam["ground_z_m"])),dim=2)
        q=(local-tf[:3,3])@tf[:3,:3]
        r=q[:,:,:2].norm(dim=2).clamp_min(1e-9);theta=torch.atan2(r,q[:,:,2])
        a=theta*(1+sum(float(v)*theta**(2*i+2) for i,v in enumerate(dist)))/r
        u=cam["fx"]*q[:,:,0]*a+cam["cx"];v=cam["fy"]*q[:,:,1]*a+cam["cy"]
        cross=((v[:,:-1]-200.5)*(v[:,1:]-200.5)<=0)&(q[:,:-1,2]>.005)&(q[:,1:,2]>.005)
        idx=torch.where(cross,torch.abs(u[:,:-1]-112.),10000.+abs(v[:,:-1]-200.5)).argmin(1,keepdim=True)
        get=lambda data,off=0:data.gather(1,idx+off)[:,0]
        dv=get(v,1)-get(v)
        t=((200.5-get(v))/torch.where(abs(dv)>.0001,dv,torch.ones_like(dv))).clamp(0,1)
        pixel=get(u)+t*(get(u,1)-get(u))
        residual=abs(get(v)+t*dv-200.5)
        def end(q):
            return p+torch.stack((h[:,0]*q[0]-h[:,1]*q[1],h[:,1]*q[0]+h[:,0]*q[1]),dim=1)
        sdf=torch.stack((side_distance(end(bounds[0])),-side_distance(end(bounds[1]))),dim=1)
        return p,d,k,pixel,residual,sdf
    def objective():
        p,d,k,u,res,sdf=properties()
        target_offset=outset*.001
        bad=F.relu(.0008-sdf)/.006
        kc=F.relu(k.abs()-8.95)/2.
        tangent_error=((p-C)*T(tangent)).sum(1)
        change=k-k.roll(1,0)
        return (bad.square().mean()+.45*torch.topk(bad.flatten(),12).values.square().mean()
                +.26*kc.square().mean()+.10*torch.topk(kc,10).values.square().mean()
                +.055*((signed*d+target_offset)/.012).square().mean()+.014*(d/.017).square().max()
                +.013*change.square().mean()+inner_weight*F.relu((signed*d+target_offset-.001)/.006).square().mean()
                +.15*inner_weight*torch.topk(F.relu((signed*d+target_offset-.002)/.006),12).values.square().mean()
                +.025*(tangent_error/.014).square().mean())
    opt=torch.optim.Adam([coeff],lr=.00020)
    for i in range(470):
        if i in (240,360):
            for g in opt.param_groups:g["lr"]*=.40
        opt.zero_grad();loss=objective();loss.backward();opt.step()
    p,d,k,u,res,sdf=properties()
    array=lambda v:v.detach().cpu().numpy()
    metrics=dict(center_mean_mm=float(abs(d).mean().detach())*1000,center_p95_mm=float(np.percentile(abs(array(d)),95))*1000,
                 min_border_px=float(np.minimum(array(u),224-array(u)).min()),max_curvature=float(abs(k).max().detach()),
                 vertical_residual=float(res.max().detach()),min_side_mm=float(sdf.min().detach())*1000,nominal_margin_px=width)
    return array(p),metrics


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("out",type=Path);p.add_argument("maps",nargs="+",type=Path);p.add_argument("--margin",type=float,default=16.)
    p.add_argument("--inner-weight",type=float,default=.035)
    p.add_argument("--outset-mm",type=float,default=0.)
    a=p.parse_args();fields={};stats={}
    for i,path in enumerate(a.maps):
        with np.load(path) as z:
            cam=json.loads(str(z["calibration"]))["camera"]
            target,report=optimize(z["center"],cam,a.margin,z["teaching_positions"] if "teaching_positions" in z else None,a.inner_weight,a.outset_mm)
            for key in ("atlas","known","center","origin","resolution"):
                fields[str(i)+"_"+key]=z[key]
            for key in ("views","view_poses"):
                if key in z:fields[str(i)+"_"+key]=z[key]
            fields[str(i)+"_target"]=target
            stats[str(i)]=report;print(i,report,flush=True)
    np.savez_compressed(a.out,**fields)
    a.out.with_suffix(".json").write_text(json.dumps(stats,indent=2))
