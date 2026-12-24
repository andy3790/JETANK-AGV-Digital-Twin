"""Observer-only rigid registration of local patches in the chassis frame."""
import math
import cv2
import numpy as np

CENTER = np.array([82.,142.])


def prepare(patch,mask):
    # Use luminance and saturation together for black tape and coloured ink.
    lum = cv2.cvtColor(patch,cv2.COLOR_BGR2GRAY).astype('f')
    chroma = cv2.cvtColor(patch,cv2.COLOR_BGR2HSV)[:,:,1].astype('f')
    im = cv2.GaussianBlur(lum-.21*chroma,(5,5),1.05)
    gx = cv2.Sobel(im,cv2.CV_32F,1,0,scale=.125)
    gy = cv2.Sobel(im,cv2.CV_32F,0,1,scale=.125)
    valid = cv2.erode(mask.astype('uint8'),np.ones((7,7),'uint8'),borderValue=0)
    return np.stack([im,gx,gy,valid],axis=2)


def warp(source,points,pose):
    a = pose[2]
    c,s = math.cos(a),math.sin(a)
    rot = points@np.array([[c,s],[-s,c]])
    uv = (rot+pose[:2]+CENTER).astype('f')
    pixels = cv2.remap(source,uv.reshape(-1,1,2),None,cv2.INTER_LINEAR)[:,0]
    return rot,pixels


def refine(old,new,prior):
    """Align the current patch to a previous patch, regularized by measured motion."""
    y,x = np.where((new[:,:,3]>0)&(new[:,:,1]**2+new[:,:,2]**2>20))
    if len(x)<100:
        return
    take = max(1,len(x)//700)
    x,y = x[::take],y[::take]
    points = np.c_[x,y]-CENTER
    values = new[y,x,0]
    pose = np.array(prior,dtype=float)
    precision = np.diag([3800.,400.,1800000.])
    for _ in range(5):
        rot,pixels = warp(old,points,pose)
        ok = pixels[:,3]>.99
        if ok.sum()<max(85,.48*len(x)) or np.ptp(rot[ok,1])<27:
            return
        diff = pixels[:,0]-values
        gain = ok/(1+(diff/20.)**2)
        gx,gy = pixels[:,1],pixels[:,2]
        jac = np.array([gx,gy,gy*rot[:,0]-gx*rot[:,1]])
        normal = jac*gain
        increment = np.linalg.solve(normal@jac.T+precision,
                          normal@diff+precision@(pose-prior))
        pose -= increment
        if np.linalg.norm(increment*[1.,1.,75.])<.045:
            break
    delta = pose-prior
    if not np.isfinite(pose).all() or abs(delta[2])>.075 or np.linalg.norm(delta[:2])>3.6:
        return
    _,a = warp(old,points,prior)
    _,b = warp(old,points,pose)
    common = (a[:,3]>.99)&(b[:,3]>.99)
    if common.sum()<80:
        return
    def cost(v):
        return float(np.minimum(abs(v[common,0]-values[common]),35.).mean())
    before,after = cost(a),cost(b)
    if after>15 or before-after<.03:
        return
    return pose,before,after
