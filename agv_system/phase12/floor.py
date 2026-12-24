"""One observer-local, metric-approximate ground mosaic. No control or map inputs."""
import base64
import math
import os
from pathlib import Path
import sys


# Optional Pi-only wheel, installed outside both the project and team virtualenv.
local = Path(os.getenv("JETANK_CV_DIR") or Path(__file__).resolve().parents[2]/"phase12deploy"/"cv")
if local.is_dir():
    sys.path.insert(0,str(local))
import cv2
import numpy as np
from . import closure, registration
from .optics import (C, S, H, FWD, LAT, PITCH, FOCAL, CENTER, PROFILE, FISHEYE,
                     ODOMETRY_RADIAL, ground, angle, radius, rays)

SIZE, PX = 1200, 340
PALETTE = dict(red=(0,9), orange=(9,20), home=(20,39), green=(40,90),
               blue=(98,123), purple=(123,157))


def projector(radial=FISHEYE):
    # One inverse lookup table avoids holes in the rectified patch.
    y,x = np.indices((128,164))
    along, right = (142-y)/PX-FWD,(x-82)/PX+LAT
    below,depth = H*C-along*S,H*S+along*C
    r = np.hypot(right,below)
    theta = np.arctan2(r,depth)
    f = radius(theta,radial)/np.maximum(1e-10,r)
    u,v = CENTER[0]+right*f*FOCAL[0],CENTER[1]+below*f*FOCAL[1]
    mask = ((u>1)&(u<222)&(v>1)&(v<222)&(np.hypot(along,right)<.33)
            &(depth>0))
    return u.astype('f'),v.astype('f'),mask


U,V,MASK = projector()
# A pixel near the footprint rim or far from the lens samples less detail.
FEATHER = np.clip(cv2.distanceTransform(MASK.astype('uint8'),cv2.DIST_L2,3)/12.,0.,1.)
QUALITY = (FEATHER*(.28+.72*np.clip(1.-np.hypot((U-111.5)/128.,(V-111.5)/169.),0.,1.))).astype('f')


def relative(old,new):
    pts = cv2.goodFeaturesToTrack(old,100,.009,6,blockSize=5)
    if pts is None or len(pts)<5:
        return
    tracked,ok,err = cv2.calcOpticalFlowPyrLK(old,new,pts,None,winSize=(19,19),maxLevel=3)
    good = (ok[:,0]>0)&(err[:,0]<19)
    a = ground(pts[good,0],ODOMETRY_RADIAL)
    b = ground(tracked[good,0],ODOMETRY_RADIAL)
    inside = (np.linalg.norm(a,axis=1)<.43)&(np.linalg.norm(b,axis=1)<.43)
    if inside.sum()<5:
        return
    transform,inliers = cv2.estimateAffinePartial2D(b[inside],a[inside],
        method=cv2.RANSAC,ransacReprojThreshold=.005,maxIters=80)
    if transform is None or inliers.sum()<max(5,.58*inside.sum()):
        return
    x,y = transform[:,0]
    if abs(math.hypot(x,y)-1)>.055:
        return
    return (*transform[:,2], math.atan2(y,x))


def fit_pose(gray, earlier, dt, ds, dw):
    angle = .575*dw
    distance = .183*ds
    dx = distance*math.sin(angle/2)
    dy = -distance*math.cos(angle/2)
    if dt < .31:
        result = relative(earlier,gray)
        if result is not None:
            x,y,da = result
            if (math.hypot(x-dx,y-dy)<.018+.085*dt and abs(da-angle)<.045+.53*dt
                    and math.hypot(x,y)<.30*dt+.005):
                return .48*x+.52*dx,.64*y+.36*dy,.67*da+.33*angle,"flow"
    return dx,dy,angle,"prior"


def distinct(zones):
    """Eliminate a weaker colour fringe only within the same measured patch.

    Thresholds are relative to each candidate, not the map scale. Disjoint
    regions, including repeated colours, stay separate.
    """
    winners = []
    for zone in sorted(zones,key=lambda z:-z["hits"]):
        poly = np.asarray(zone["polygon"],dtype="f")
        area = cv2.contourArea(poly)
        if area<=0:
            continue
        for kept in winners:
            other = np.asarray(kept["polygon"],dtype="f")
            size = cv2.contourArea(other)
            if zone["hits"] > kept["hits"]*.60 or area>size*.72:
                continue
            dist = np.linalg.norm(np.subtract(zone["center"],kept["center"]))
            if dist > .6*math.sqrt(size):
                continue
            overlap = cv2.intersectConvexConvex(poly,other)[0]
            if overlap >= .2*area:
                break
        else:
            winners.append(zone)
    return [z for z in zones if z in winners]


def encode(image):
    ok,out = cv2.imencode(".jpg",image,[cv2.IMWRITE_JPEG_QUALITY,82])
    if not ok:
        raise ValueError("encode")
    return base64.b64encode(out).decode("ascii")


def visual_delta(previous, gray, dt):
    """Camera-only registration. Never integrate button state or simulated travel."""
    if dt < .31:
        match = relative(previous, gray)
        if match is not None:
            x, y, yaw = match
            if math.hypot(x, y) < .30*dt+.005 and abs(yaw) < 3.2*dt+.015:
                if math.hypot(x, y) < .0015 and abs(yaw) < .005:
                    return 0., 0., 0., "still"
                return x, y, yaw, "flow"
    return 0., 0., 0., "untracked"


class Floor:
    def __init__(self, *, camera_only=False):
        self.camera_only = camera_only
        self.grid = np.full((SIZE,SIZE,3),(48,35,23),np.uint8)
        self.observed = np.zeros((SIZE,SIZE),np.uint8)
        self.quality = np.zeros((SIZE,SIZE),'f')
        self.feature = None
        self.aligned = 0
        self.residual = np.zeros(2)
        self.prev = None
        self.pos = np.array([SIZE/2,SIZE/2])
        self.theta = 0.
        self.frames = self.flows = self.lost = 0
        self.trail,self.zones = [],{}
        self.low,self.high = self.pos.copy(),self.pos.copy()
        self.last_source = "origin"
        self.registered = True
        self.samples = []
        self.loop = None

    def add(self,seq,t,s,w,jpeg):
        if self.loop:
            return False
        if self.prev:
            n,stamp,old_s,old_w,previous = self.prev
            if seq<=n or t<=stamp or s<old_s:
                return False
        frame = cv2.imdecode(np.frombuffer(jpeg,np.uint8),cv2.IMREAD_COLOR)
        if frame is None or frame.shape != (224,224,3):
            return False
        gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
        patch = cv2.remap(frame,U,V,cv2.INTER_LINEAR)
        feature = registration.prepare(patch,MASK)
        if self.prev:
            dt = t-stamp
            if dt>1.1 or s-old_s>dt*1.1 or abs(w-old_w)>1.4*dt:
                # No invented bridge over a prolonged gap. Start another local tile.
                count = self.lost+1
                self.__init__(camera_only=self.camera_only)
                self.lost = count
                self.registered = False
            else:
                if self.camera_only:
                    dx,dy,angle,self.last_source = visual_delta(previous,gray,dt)
                else:
                    dx,dy,angle,self.last_source = fit_pose(gray,previous,dt,s-old_s,w-old_w)
                self.flows += int(self.last_source=="flow")
                if dt<.31 and (self.last_source=="flow" if self.camera_only else s>old_s or w!=old_w):
                    match = registration.refine(self.feature,feature,(PX*dx,PX*dy,angle))
                    if match is not None:
                        pose,before,after = match
                        dx,dy,angle = pose[0]/PX,pose[1]/PX,float(pose[2])
                        self.aligned += 1
                        self.residual += before,after
                        self.last_source = "aligned"
                c,sn = math.cos(self.theta),math.sin(self.theta)
                self.pos += PX*np.array([c*dx-sn*dy,sn*dx+c*dy])
                self.theta = math.atan2(math.sin(self.theta+angle),math.cos(self.theta+angle))
        self.prev = seq,t,s,w,gray
        self.feature = feature
        self.camera = jpeg
        self.frames += 1
        if not self.camera_only and self.frames<=closure.LIMIT and self.registered:
            self.samples.append((seq,t,self.pos.copy(),self.theta,patch))
        else:
            self.samples.clear()
        return self.paint(patch,seq)

    def paint(self,patch,seq):
        c,sn = math.cos(self.theta),math.sin(self.theta)
        # Rotate the local patch around the chassis using an inverse warp.
        rot = np.array([[c,-sn],[sn,c]])
        center = self.pos+rot@np.array([0.,-78.])
        origin = np.floor(center-107).astype(int)
        mat = np.column_stack((rot,self.pos-origin-rot@np.array([82.,142.])))
        x,y = origin
        if not (0<=x<=SIZE-214 and 0<=y<=SIZE-214):
            self.registered = False
            self.last_source = "outside"
            return False
        tile = cv2.warpAffine(patch,mat,(214,214))
        mask = cv2.warpAffine(MASK.astype('uint8'),mat,(214,214),flags=cv2.INTER_NEAREST)>0
        dst = self.grid[y:y+214,x:x+214]
        seen = self.observed[y:y+214,x:x+214]
        quality = self.quality[y:y+214,x:x+214]
        weight = cv2.warpAffine(QUALITY,mat,(214,214))
        weight[~mask] = 0.
        # Bound history so a later, better observation can replace a poor one.
        history = np.minimum(quality,1.1)
        blend = cv2.blendLinear(dst,tile,history,weight)
        dst[mask] = blend[mask]
        first = mask&(seen==0)
        dst[first] = tile[first]
        quality[mask] = history[mask]+weight[mask]
        seen[mask] = 1
        yy,xx = np.where(mask)
        self.low = np.minimum(self.low,np.minimum(self.pos,origin+[xx.min(),yy.min()]))
        self.high = np.maximum(self.high,np.maximum(self.pos,origin+[xx.max(),yy.max()]))
        if not self.trail or np.linalg.norm(self.pos-self.trail[-1])>2:
            self.trail.append(self.pos.copy())
            self.trail = self.trail[-800:]
        self.observe(patch,mat,origin,seq)
        return True

    def observe(self,patch,mat,origin,seq):
        h,s,v = cv2.split(cv2.cvtColor(patch,cv2.COLOR_BGR2HSV))
        valid = MASK&(s>=74)&(v>=72)
        for key,(a,b) in PALETTE.items():
            pixels = valid&(((h>=a)&(h<b)) | ((h>=174) if key=="red" else False))
            if pixels.sum()<125:
                continue
            n,labels,stats,_ = cv2.connectedComponentsWithStats(pixels.astype("uint8"))
            biggest = 1+np.argmax(stats[1:,4])
            if stats[biggest,4]<110:
                continue
            # Retain connected panels split in two by the painted line.
            ys,xs = np.where(np.isin(labels,1+np.flatnonzero(stats[1:,4]>=75)))
            pts = np.column_stack((xs,ys))@mat[:,:2].T+mat[:,2]+origin
            if np.ptp(pts,axis=0).max()>.285*PX:
                continue
            key0 = next((i for i,z in enumerate(self.zones.get(key,[]))
                         if np.linalg.norm(pts.mean(0)-z["center"])<.205*PX),None)
            group = self.zones.setdefault(key,[])
            if key0 is None:
                if len(group)>=8:
                    continue
                group.append(dict(n=0,hull=None))
                key0 = len(group)-1
            z = group[key0]
            candidates = pts if z["hull"] is None else np.vstack((z["hull"],pts))
            hull = cv2.convexHull(candidates.astype('f')).reshape(-1,2)
            if np.ptp(hull,axis=0).max()>.285*PX:
                continue
            z.update(n=z["n"]+1,hull=hull,center=(hull.min(0)+hull.max(0))/2,last=seq)

    def finish(self,direction):
        """Called once after confirmed home arrival. Commit a complete tile only."""
        before = self.scene()
        if not before or self.loop:
            return None
        before["camera"] = ""
        poses = [[seq,t,*p,a] for seq,t,p,a,_ in self.samples]
        report = dict(before=before,raw=poses,scale=PX,direction=direction)
        try:
            if not self.registered or self.lost:
                self.loop = dict(status="gap")
            elif len(self.samples)!=self.frames:
                self.loop = dict(status="capacity")
            else:
                colors = {z["key"] for z in before["zones"]}
                info,corrected = closure.solve(self.samples,MASK,PX,direction,colors)
                if corrected is not None:
                    tile = Floor()
                    for sample,pose in zip(self.samples,corrected):
                        tile.pos,tile.theta = pose[:2],closure.wrap(pose[2])
                        if not tile.paint(sample[-1],sample[0]):
                            info["status"] = "outside"
                            break
                    else:
                        for field in ("pos","theta","grid","observed","quality","low","high","trail","zones"):
                            setattr(self,field,getattr(tile,field))
                        report["corrected"] = corrected.tolist()
                self.loop = info
        except (cv2.error,ArithmeticError,ValueError):
            self.loop = dict(status="error")
        finally:
            self.samples.clear()
        report["after"] = dict(self.scene(),camera="")
        return report

    def scene(self):
        if not self.frames:
            return None
        side = int(max(220,np.max(self.high-self.low)+64))
        side = min(SIZE,side)
        origin = np.clip(((self.high+self.low-side)/2).astype(int),0,SIZE-side)
        x,y = origin
        view = self.grid[y:y+side,x:x+side]
        def local(pts):
            return np.round((np.asarray(pts)-origin)/side,5).tolist()
        zones = []
        for key,group in self.zones.items():
            for z in group:
                if z["n"]<3 or cv2.contourArea(z["hull"])<235:
                    continue
                hull = cv2.approxPolyDP(z["hull"],1.8,True).reshape(-1,2)
                zones.append(dict(key=key,polygon=local(hull),center=local(z["center"]),hits=z["n"]))
        if side>540:
            view = cv2.resize(view,(540,540),interpolation=cv2.INTER_AREA)
        return dict(texture=encode(view),camera=base64.b64encode(self.camera).decode("ascii"),
                    coverage=int(self.observed.sum()),side=side,point=local(self.pos),
                    origin=origin.tolist(),loop=self.loop,fisheye=list(FISHEYE),
                    aligned=self.aligned,residual=(self.residual/max(1,self.aligned)).tolist(),
                    yaw=self.theta,path=local(self.trail),zones=distinct(zones),frames=self.frames,
                    flow=self.flows,lost=self.lost,source=self.last_source,
                    idx=self.prev[0],registered=self.registered)
