"""Reconstruct the printed stripe from independent teaching RGB, PWM and fixed camera calibration."""
import argparse
import json
import math
from pathlib import Path
import sys
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"mobilenetv2_tools"),str(ROOT/"virtual_track")]
from jetank_ml.camera import pixels_to_ground
from jetank_ml.model import load_checkpoint
from drive_model import integrate
from jetank_ml.taught_curve import upper_view


def odometry(commands,times,drive):
    pose=dict(x=0.,y=0.,yaw=0.)
    vel=(0.,0.);now=0.;seq=[]
    for (left,right),end in zip(commands,times):
        seq.append([pose["x"],pose["y"],pose["yaw"]])
        dt=end-now;now=end
        while dt>1e-8:
            step=min(.01,dt);pose,vel=integrate(pose,vel,left,right,step,drive);dt-=step
    return np.array(seq)


def transform(q,pose):
    x,y,h=pose;c,s=np.cos(h),np.sin(h)
    return q@np.array([[c,s],[-s,c]])+[x,y]


def periodic_smooth(x,rad):
    weights=np.exp(-.5*(np.arange(-rad,rad+1)/max(1.,rad/2))**2);weights/=weights.sum()
    return sum(w*np.roll(x,i,axis=0) for i,w in zip(range(-rad,rad+1),weights))


def resample(x,n,closed=True):
    point=np.concatenate([x,x[:1]]) if closed else x
    lens=np.r_[0,np.cumsum(np.linalg.norm(np.diff(point,axis=0),axis=1))]
    at=np.linspace(0,lens[-1],n,endpoint=not closed)
    return np.stack([np.interp(at,lens,point[:,k]) for k in (0,1)],axis=1)


def image_values(arr,xy,origin,scale):
    uv=(xy-origin)/scale
    i=np.floor(uv).astype(int);i=np.clip(i,0,[arr.shape[1]-2,arr.shape[0]-2])
    d=np.clip(uv-i,0,1);x,y=i[...,0],i[...,1];u=d[...,0,None];v=d[...,1,None]
    return ((1-u)*(1-v)*arr[y,x]+u*(1-v)*arr[y,x+1]+(1-u)*v*arr[y+1,x]+u*v*arr[y+1,x+1])


def route_from_points(samples):
    s=np.array(samples)
    # A driven lap can contain a pause and a little overlap at its seam.
    filtered=np.median(np.stack([np.roll(s,i,axis=0) for i in range(-2,3)]),axis=0)
    filtered[:2]=s[:2];filtered[-2:]=s[-2:]
    path_len=np.r_[0,np.cumsum(np.linalg.norm(np.diff(filtered,axis=0),axis=1))]
    hits=[]
    for a in range(3,len(s)//3):
        v=filtered[a+3]-filtered[a-3]
        for b in range(2*len(s)//3,len(s)-3):
            if path_len[b]-path_len[a]<1.65:continue
            w=filtered[b+3]-filtered[b-3]
            agree=v@w/max(np.linalg.norm(v)*np.linalg.norm(w),1e-9)
            if agree>.78:hits.append((np.linalg.norm(filtered[b]-filtered[a])+.009*(1-agree),a,b))
    if not hits:raise ValueError("No repeat observation of the starting stripe")
    distance,i,j=min(hits)
    if distance>.065:raise ValueError(("Teaching circuit did not close",distance))
    return periodic_smooth(resample(filtered[i:j],320),2),float(distance)


def refine(center,atlas,origin,scale):
    for _ in range(3):
        tangent=np.roll(center,-2,axis=0)-np.roll(center,2,axis=0);tangent/=np.linalg.norm(tangent,axis=1,keepdims=True)
        normal=np.stack([-tangent[:,1],tangent[:,0]],axis=1)
        delta=np.arange(-.015,.0151,.001)
        def luma(offset):
            xy=center[:,None,:]+normal[:,None,:]*(delta+offset)[None,:,None]
            return image_values(atlas,xy,origin,scale)@np.array([.2126,.7152,.0722])
        # Locate both pigment boundaries. Keep the previously observed branch at crossings.
        scores=np.minimum(luma(-.014)-luma(-.005),luma(.014)-luma(.005))
        scores-=np.abs(delta)[None,:]*1200.
        pos=scores.argmax(1);shift=np.where(scores.max(1)>11.,delta[pos],0.)
        center+=normal*periodic_smooth(shift,2)[:,None]*.85
        center=periodic_smooth(resample(center,len(center)),1)
    return resample(center,256)


def trace_pigment(initial,atlas,origin,scale):
    """Choose a continuous dark stripe through junctions in the photographed corridor."""
    center=resample(periodic_smooth(initial,3),256)
    for radius in (.052,.026):
        delta=np.arange(-radius,radius+.0005,.0015)
        tan=np.roll(center,-3,axis=0)-np.roll(center,3,axis=0)
        tan/=np.linalg.norm(tan,axis=1,keepdims=True)
        normal=np.stack((-tan[:,1],tan[:,0]),axis=1)
        def sample(off):
            xy=center[:,None,:]+normal[:,None,:]*(delta+off)[None,:,None]
            return image_values(atlas,xy,origin,scale)
        central=sample(0.)
        effective=np.stack([sample(-.0045),central,sample(.0045)])
        luminance=effective@np.array([.2126,.7152,.0722])
        dark_floor=np.percentile(luminance[1],6,axis=1,keepdims=True)
        pigment=np.clip((luminance-dark_floor-5.)/37.,0.,5.).mean(0)
        chroma=np.clip((np.ptp(effective,axis=3)-24.)/50.,0.,4.).mean(0)
        side_l=sample(-.014)@np.array([.2126,.7152,.0722])
        side_r=sample(.014)@np.array([.2126,.7152,.0722])
        rims=np.clip((np.minimum(side_l,side_r)-luminance[1])/65.,0.,1.4)
        cost=1.5*pigment+.6*chroma-.60*rims+.06*(delta[None,:]/.019)**2
        trans=.25*((delta[:,None]-delta)/.005)**2
        back=[];value=np.zeros(len(delta))
        for row in np.tile(cost,(3,1)):
            joint=value[:,None]+trans
            prev=joint.argmin(0);back.append(prev)
            value=row+joint[prev,np.arange(len(delta))];value-=value.min()
        idx=int(value.argmin());path=[]
        for prev in reversed(back):path.append(idx);idx=prev[idx]
        chosen=delta[np.array(path[::-1])[len(center):2*len(center)]]
        center=resample(periodic_smooth(center+normal*periodic_smooth(chosen,2)[:,None],1),256)
    return center


def main(args):
    with np.load(args.samples) as data:
        assert set(data.files)=={"rgb","steps","pwm","times","calibration"}
        frames=data["rgb"];config=json.loads(str(data["calibration"]))
        pose=odometry(data["pwm"],data["times"],config["drive"])[data["steps"]]
    camera=config["camera"];step=.0024
    origin=pose[:,:2].min(0)-.56
    size=np.ceil((pose[:,:2].max(0)+.56-origin)/step).astype(int)
    acc=np.zeros((size[1],size[0],3));weight=np.zeros(acc.shape[:2])
    vv,uu=np.mgrid[73:224:2,3:222:2];pixels=np.stack((uu.ravel()+.5,vv.ravel()+.5),axis=1)
    body=pixels_to_ground(pixels,camera)
    valid=(body[:,0]>.06)&(body[:,0]<.53)&(abs(body[:,1])<.31)
    u,v=uu.ravel()[valid],vv.ravel()[valid];body=body[valid]
    quality=np.minimum(1.,(v-58)/55.)*(.35+.65*(1-abs(u-112.)/112.))
    for rgb,position in zip(frames,pose):
        xy=(transform(body,position)-origin)/step;i=np.floor(xy).astype(int);d=xy-i
        for ax,ay in [(0,0),(1,0),(0,1),(1,1)]:
            w=quality*(d[:,0] if ax else 1-d[:,0])*(d[:,1] if ay else 1-d[:,1])
            ind=(i[:,1]+ay,i[:,0]+ax)
            np.add.at(weight,ind,w);np.add.at(acc,ind,rgb[v,u]*w[:,None])
    known=weight>.05;atlas=acc/np.maximum(weight[:,:,None],.0001)
    for _ in range(3):
        cnt=sum(np.roll(known.astype(float),q,axis=(0,1)) for q in [(-1,0),(1,0),(0,-1),(0,1)])
        total=sum(np.roll(atlas*known[:,:,None],q,axis=(0,1)) for q in [(-1,0),(1,0),(0,-1),(0,1)])
        new=(~known)&(cnt>0);atlas[new]=total[new]/cnt[new,None];known|=new
    model,_=load_checkpoint(args.model);model.cuda().eval();pred=[];scores=[]
    mean=torch.tensor([.485,.456,.406],device="cuda").view(1,3,1,1);std=torch.tensor([.229,.224,.225],device="cuda").view(1,3,1,1)
    with torch.no_grad():
        for rgb in np.array_split(frames,math.ceil(len(frames)/32)):
            x=torch.tensor(rgb,device="cuda").permute(0,3,1,2)/255.
            xy,wp,rd=model.road_from_image((x-mean)/std)
            pred.extend(xy[:,:1].cpu().numpy());scores.extend((wp[:,0].sigmoid()*rd[:,0].sigmoid()).cpu().numpy())
    world=[transform(pixels_to_ground(uv,camera),p)[0] for uv,p,score in zip(pred,pose,scores) if score>.6]
    initial,seam=route_from_points(world);center=trace_pigment(refine(initial,atlas,origin,step),atlas,origin,step)
    np.savez_compressed(args.out,atlas=np.clip(atlas,0,255).astype(np.uint8),known=known.astype(np.uint8),
             center=center,teaching_positions=pose[:,:2],views=np.stack([upper_view(im) for im in frames]).astype(np.float16),view_poses=pose,origin=origin,resolution=step,calibration=json.dumps(config))
    print("observations",len(frames),"seam residual",seam,"visible route length",
          np.linalg.norm(center-np.roll(center,1,0),axis=1).sum(),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("samples","model","out"):p.add_argument(k,type=Path)
    main(p.parse_args())
