"""Locate the onboard RGB on an independently taught printed mat and track its learned corner profile."""
import math
import os
import numpy as np
from .camera import pixels_to_ground


def world_samples(body,poses):
    c=np.cos(poses[:,2:3]);s=np.sin(poses[:,2:3])
    return (poses[:,:1]+c*body[:,0]-s*body[:,1],poses[:,1:2]+s*body[:,0]+c*body[:,1])


def upper_view(image):
    # Room and mat-edge appearance disambiguates geometrically similar corners at startup.
    return image[:96].reshape(6,16,14,16,3).mean((1,3)).reshape(-1,3).astype(np.float32)


class VisualRoute:
    def __init__(self,archive,i):
        prefix=str(i)+"_"
        self.atlas=archive[prefix+"atlas"]
        self.known=archive[prefix+"known"]
        self.origin=archive[prefix+"origin"]
        self.scale=float(archive[prefix+"resolution"])
        center=archive[prefix+"center"]
        self.target=archive[prefix+"target"]
        d=np.roll(self.target,-1,axis=0)-self.target
        self.seg=d;self.ds=np.linalg.norm(d,axis=1)
        self.cum=np.r_[0.,np.cumsum(self.ds)];self.length=self.cum[-1]
        unit=d/self.ds[:,None];self.angle=np.arctan2(unit[:,1],unit[:,0])
        turn=np.roll(self.angle,-1)-self.angle
        self.curvature=np.arctan2(np.sin(turn),np.cos(turn))/(.5*(self.ds+np.roll(self.ds,-1)))
        tangent=np.roll(center,-2,axis=0)-np.roll(center,2,axis=0)
        angle=np.arctan2(tangent[:,1],tangent[:,0])[::2]
        i,offset,yaw=np.meshgrid(np.arange(len(angle)),[-.042,-.021,0.,.021,.042],np.linspace(-.48,.48,7),indexing="ij")
        i=i.ravel();lat=offset.ravel();h=angle[i]
        self.starts=np.column_stack((center[2*i,0]-lat*np.sin(h),center[2*i,1]+lat*np.cos(h),h+yaw.ravel()))
        self.views=archive[prefix+"views"] if prefix+"views" in archive else None
        if self.views is not None:
            vp=archive[prefix+"view_poses"]
            d2=((self.starts[:,None,:2]-vp[None,:,:2])**2).sum(2)/.095**2
            hd=self.starts[:,None,2]-vp[None,:,2]
            self.view_ids=np.argpartition(d2+(2-2*np.cos(hd))/.40**2,5,axis=1)[:,:5]

    def upper_cost(self,obs):
        if self.views is None:return np.zeros(len(self.starts))
        d=self.views.astype(np.float32)-obs
        bias=np.clip(np.median(d,axis=1),-22.,22.)
        error=np.minimum(abs(d-bias[:,None,:]),48.).mean((1,2))
        return error[self.view_ids].min(1)

    def colors(self,body,poses,linear=True):
        x,y=world_samples(body,poses)
        u=(x-self.origin[0])/self.scale;v=(y-self.origin[1])/self.scale
        x=np.clip(np.floor(u).astype(int),0,self.atlas.shape[1]-2)
        y=np.clip(np.floor(v).astype(int),0,self.atlas.shape[0]-2)
        known=self.known[y,x].astype(bool)
        if not linear:return self.atlas[y,x],known
        u=np.clip(u-x,0,1)[:,:,None];v=np.clip(v-y,0,1)[:,:,None]
        return ((1-u)*(1-v)*self.atlas[y,x]+u*(1-v)*self.atlas[y,x+1]+(1-u)*v*self.atlas[y+1,x]+u*v*self.atlas[y+1,x+1]),known

    def follow(self,pose,opts):
        xy=pose[:2]
        alpha=np.clip(np.sum((xy-self.target)*self.seg,axis=1)/(self.ds**2),0,1)
        proj=self.target+alpha[:,None]*self.seg
        i=int(np.argmin(np.sum((proj-xy)**2,axis=1)))
        arc=self.cum[i]+alpha[i]*self.ds[i]
        tangent=self.angle[i];side=np.array([-math.sin(tangent),math.cos(tangent)])
        lateral=float((proj[i]-xy)@side)
        # Advance feed-forward curvature by approximately one measured drive time constant.
        query=(arc+opts.get("preview_m",.011))%self.length
        center_s=self.cum[1:]
        ref=float(np.interp(query,center_s,self.curvature,period=self.length))
        cos_h=np.interp(arc,self.cum[:-1]+.5*self.ds,np.cos(self.angle),period=self.length)
        sin_h=np.interp(arc,self.cum[:-1]+.5*self.ds,np.sin(self.angle),period=self.length)
        ref_h=math.atan2(sin_h,cos_h)
        # Cross-track sign is expressed in the direction of the teaching traversal.
        heading=math.atan2(math.sin(ref_h-pose[2]),math.cos(ref_h-pose[2]))
        k=ref+opts.get("heading_gain",26.)*math.sin(heading)+opts.get("lateral_gain",240.)*lateral
        return k,dict(reference_curvature=ref,lateral_m=lateral,heading_rad=heading,taught_progress_m=arc)


class TaughtNavigator:
    cache={}
    def __init__(self,file,cam,opts):
        self.opts=opts
        yy,xx=np.meshgrid(np.array([90,104,120,135,151,167,182,195,208,218]),np.arange(9,219,8),indexing="ij")
        self.u,self.v=xx.ravel(),yy.ravel()
        self.body=pixels_to_ground(np.column_stack((self.u+.5,self.v+.5)),cam)
        camera_key=tuple(np.array(cam["body_from_camera_opencv"]).ravel())+tuple(cam[k] for k in ("fx","fy","cx","cy"))+tuple(cam["distortion"])
        key=(os.path.abspath(str(file)),camera_key)
        if key not in self.cache:
            with np.load(str(file),allow_pickle=False) as z:
                paths=[VisualRoute(z,i) for i in range(2)]
            for route in paths:
                cols=[];masks=[]
                for block in np.array_split(route.starts,12):
                    a,b=route.colors(self.body,block,False);cols.append(a);masks.append(b)
                route.rgb=np.concatenate(cols);route.valid=np.concatenate(masks)
            self.cache[key]=paths
        self.routes=self.cache[key]
        self.reset()

    def reset(self):
        self.path=None;self.pose=None;self.frames=0;self.photo_error=None
        self.hypotheses=[]

    def transport(self,motion):
        if self.pose is None:return
        locations=[h["pose"] for h in self.hypotheses] if self.hypotheses else [self.pose]
        for pose in locations:
            c,s=math.cos(pose[2]),math.sin(pose[2])
            pose+=np.array([c*motion["x"]-s*motion["y"],s*motion["x"]+c*motion["y"],motion["yaw"]])

    def photo(self,img):
        u,v=self.u,self.v
        return sum(img[v+dy,u+dx].astype(np.float32) for dy,dx in ((0,0),(-1,0),(1,0),(0,-1),(0,1)))*.2

    @staticmethod
    def scores(obs,colors,known):
        diff=colors.astype(np.float32)-obs
        n=np.maximum(known.sum(1),1)
        bias=np.clip((np.clip(diff,-28,28)*known[:,:,None]).sum(1)/n[:,None],-26,26)
        res=np.abs(diff-bias[:,None,:])
        cost=(np.minimum(res,44.).mean(2)*known).sum(1)/n
        return cost+np.maximum(.74-n/float(known.shape[1]),0)*36.

    def refine(self,path,pose,obs,steps):
        # Small photometric alignment around the wheel-odometry prediction.
        offsets=np.array([[a,b,c] for a in (-1,0,1) for b in (-1,0,1) for c in (-1,0,1)])
        last=999.
        for shift,turn in steps:
            candidates=pose+offsets*[shift,shift,turn]
            colors,known=path.colors(self.body,candidates)
            scores=self.scores(obs,colors,known)
            k=int(scores.argmin());pose=candidates[k];last=float(scores[k])
        return pose,last

    def locate(self,image):
        obs=self.photo(image)
        if self.pose is None:
            candidates=[]
            upper=upper_view(image)
            for i,path in enumerate(self.routes):
                costs=[]
                for a,b in zip(np.array_split(path.rgb,14),np.array_split(path.valid,14)):
                    costs.extend(self.scores(obs,a,b))
                upper_cost=path.upper_cost(upper)
                rank=np.array(costs)+.85*upper_cost
                # Keep the best view in each short route section; repeated corners
                # sometimes agree on the first still frame but diverge in motion.
                sectors=np.array_split(np.arange(len(rank)),24)
                seeds=[sector[np.argmin(rank[sector])] for sector in sectors]
                seeds+=list(np.argsort(rank)[:5])
                for j in set(seeds):
                    p,v=self.refine(path,path.starts[j],obs,[(.011,.067),(.005,.029),(.002,.012),(.001,.006)])
                    candidates.append(dict(cost=float(v+.85*upper_cost[j]),photo=v,path=i,pose=p))
            for h in sorted(candidates,key=lambda x:x["cost"]):
                if any(h["path"]==q["path"] and np.linalg.norm(h["pose"][:2]-q["pose"][:2])<.075 for q in self.hypotheses):
                    continue
                self.hypotheses.append(h)
                if len(self.hypotheses)==8:break
            best=self.hypotheses[0]
            self.photo_error,self.path,self.pose=best["photo"],best["path"],best["pose"]
        elif self.hypotheses:
            if self.frames%3==0:
                for h in self.hypotheses:
                    proposed,cost=self.refine(self.routes[h["path"]],h["pose"],obs,[(.0032,.019),(.0012,.007)])
                    if cost<24.:
                        h["pose"]+=.70*(proposed-h["pose"])
                    h["cost"]=.77*h["cost"]+.23*cost
                    h["photo"]=cost
                best=min(self.hypotheses,key=lambda h:h["cost"])
                self.photo_error,self.path,self.pose=best["photo"],best["path"],best["pose"]
                ordered=sorted(h["cost"] for h in self.hypotheses)
                if self.frames>=96 or (self.frames>=48 and ordered[1]-ordered[0]>3.5):
                    self.hypotheses=[]
        elif self.frames%3==0:
            proposal,self.photo_error=self.refine(self.routes[self.path],self.pose,obs,[(.0024,.010),(.0009,.004)])
            if self.photo_error<21.:
                self.pose=self.pose+.55*(proposal-self.pose)
        self.frames+=1
        return self.photo_error<29.

    def command(self,image):
        if not self.locate(image):return None,dict(map_match=False,photo_error=self.photo_error)
        k,info=self.routes[self.path].follow(self.pose,self.opts)
        info.update(map_match=True,photo_error=float(self.photo_error),teaching_traversal=int(self.path))
        return k,info
