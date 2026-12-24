"""One-lap, observer-only visual loop closure for rectified floor patches."""
import math
import cv2
import numpy as np

LIMIT = 700
CENTER = np.array([82.,142.])


def rotate(a):
    c,s = math.cos(a),math.sin(a)
    return np.array([[c,-s],[s,c]])


def wrap(a):
    return math.atan2(math.sin(a),math.cos(a))


def view(samples, mask):
    """Fuse a short strip in the first sample's chassis coordinates."""
    anchor,angle = samples[0][2:4]
    weight = np.zeros(mask.shape,'f')
    rgb = np.zeros((*mask.shape,3),'f')
    for _,_,p,a,patch in samples[:8]:
        if np.linalg.norm(p-anchor)>24:
            break
        r = rotate(a-angle)
        m = np.column_stack((r,CENTER-r@CENTER+rotate(-angle)@(p-anchor)))
        warped = cv2.warpAffine(patch,m,mask.shape[::-1])
        valid = cv2.warpAffine(mask.astype('uint8'),m,mask.shape[::-1],flags=cv2.INTER_NEAREST)
        weight += valid
        rgb += warped*valid[:,:,None]
    return (rgb/np.maximum(1.,weight[:,:,None])).astype('uint8'),mask & (weight>=1)


def signals(im, mask):
    # Ink is dark across all channels. Saturation supplies pad edges even on
    # featureless floors. Do not let a dark coloured pad count twice as ink.
    h,s,v = cv2.split(cv2.cvtColor(im,cv2.COLOR_BGR2HSV))
    ink = np.clip((112.-v)/55.,0.,1.)
    paint = np.clip((s.astype('f')-58.)/65.,0.,1.)*(v>=72)
    ink *= 1-paint
    features = np.stack([ink,.72*paint],axis=-1).astype('f')
    features = cv2.GaussianBlur(features,(5,5),1.2)*mask[:,:,None]
    return features,mask.astype('f'),h


def register(start,end):
    """Symmetric soft Dice over visible support for each SE(2) hypothesis.

    Translation is the measured final chassis offset, in the first local frame.
    A second peak far from the winner signals a non-identifiable straight road.
    """
    a,ma,ha = signals(*start)
    b,mb,hb = signals(*end)
    if min(a[:,:,0].sum(),b[:,:,0].sum())<260:
        return dict(status="low_contrast")
    # A pivot can leave the launch pose more than 40 px behind the stop.
    # Preserve extra search space outside the accepted displacement.
    radius = 62
    def pad(x):
        return cv2.copyMakeBorder(x,radius,radius,radius,radius,cv2.BORDER_CONSTANT)
    pa,pm,aa = pad(a),pad(ma),pad((a*a).sum(2))
    y,x = np.mgrid[-radius:radius+1,-radius:radius+1]
    dist = np.hypot(x,y)
    surf = []
    for angle in range(-36,37,2):
        r = rotate(math.radians(angle))
        mat = np.column_stack((r,CENTER-r@CENTER))
        def warp(im):
            # Retain only the common forward footprint.
            return cv2.warpAffine(im,mat,ma.shape[::-1])
        def corr(u,v):
            return cv2.matchTemplate(u,v,cv2.TM_CCORR)
        rb = warp(b)
        rm = warp(mb)
        overlap = corr(pm,rm)
        denom = corr(aa,rm)+corr(pm,(rb*rb).sum(2))
        score = 2*corr(pa,rb)/np.maximum(denom,1.)
        support = overlap/min(ma.sum(),mb.sum())
        score[(support<.36)|(denom<650)|(dist>radius)] = -1
        # Prefer hypotheses explaining more of both images at equal fit.
        surf.append(score-.035*(1-support))
    volume = np.stack(surf)
    i,j,k = np.unravel_index(volume.argmax(),volume.shape)
    dx,dy,deg = int(x[j,k]),int(y[j,k]),int(i*2-36)
    r = rotate(math.radians(deg))
    mat = np.column_stack((r,CENTER-r@CENTER+[dx,dy]))
    # Measure the same clipped support used by the score, with extra
    # hypotheses outside the acceptance window to expose boundary optima.
    rolled = cv2.warpAffine(mb,np.column_stack((r,CENTER-r@CENTER)),ma.shape[::-1])
    coverage = float(corr(pm,rolled)[j,k]/min(ma.sum(),mb.sum()))
    alternative = ((np.hypot(x-dx,y-dy)>16)[None,:,:] |
                   (abs(np.arange(len(surf))-i)[:,None,None]>8))
    best = float(volume[i,j,k])
    margin = best-float(volume[alternative].max())
    info = dict(score=round(best,4),margin=round(margin,4),overlap=round(coverage,4),
                offset=[dx,dy],degrees=deg)
    if best<.69:
        return dict(info,status="weak_match")
    if coverage<.41 or abs(deg)>=36 or math.hypot(dx,dy)>=56:
        return dict(info,status="search_limit")
    if margin<.035 or (math.hypot(dx,dy)>=39 and (best<.80 or margin<.07)):
        return dict(info,status="ambiguous")
    joint = (a[:,:,1]>.45)&(cv2.warpAffine(b[:,:,1],mat,ma.shape[::-1])>.45)
    if joint.sum()>140:
        hue = cv2.warpAffine(hb,mat,ma.shape[::-1],flags=cv2.INTER_NEAREST)
        diff = abs(hue[joint].astype(int)-ha[joint])
        if np.median(np.minimum(diff,180-diff))>15:
            return dict(info,status="color_mismatch")
    return dict(info,status="closed")


def adjust(raw,offset,degrees):
    """Distribute yaw drift by arc length, re-integrate, distribute residual xy."""
    delta = np.diff(raw[:,:2],axis=0)
    length = np.r_[0.,np.cumsum(np.linalg.norm(delta,axis=1))]
    alpha = length/max(length[-1],1e-9)
    yaw = wrap(raw[0,2]+math.radians(degrees)-raw[-1,2])*alpha
    steps = np.array([rotate(a)@dp for a,dp in zip((yaw[:-1]+yaw[1:])/2,delta)])
    xy = np.vstack([raw[0,:2],raw[0,:2]+steps.cumsum(0)])
    residual = raw[0,:2]+rotate(raw[0,2])@offset-xy[-1]
    xy += alpha[:,None]*residual
    return np.column_stack([xy,raw[:,2]+yaw])


def solve(samples,mask,scale,direction,colors):
    if len(samples)<75 or len(colors)<4 or direction not in ("cw","ccw"):
        return dict(status="insufficient"),None
    raw = np.array([[*p,a] for _,_,p,a,_ in samples])
    angles = np.unwrap(raw[:,2])
    rotation = (angles[-1]-angles[0])*(1 if direction=="cw" else -1)
    length = np.linalg.norm(np.diff(raw[:,:2],axis=0),axis=1).sum()
    if not 4.45<rotation<8.1 or not 2*scale<length<5*scale:
        return dict(status="incomplete"),None
    gap = np.linalg.norm(raw[-1,:2]-raw[0,:2])
    if gap>.56*scale:
        return dict(status="too_far"),None
    info = register(view(samples,mask),view(samples[::-1],mask))
    info.update(raw_gap=round(float(gap),3),raw_yaw=round(math.degrees(wrap(rotation))*
                (1 if direction=="cw" else -1),3))
    if info["status"]!="closed":
        return info,None
    corrected = adjust(raw,info["offset"],info["degrees"])
    if np.linalg.norm(corrected[:,:2]-raw[:,:2],axis=1).max()>.60*scale:
        return dict(info,status="excessive"),None
    return info,corrected
