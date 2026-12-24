"""Replay derived lens correspondences. No actuator, network or on-device fitting."""
import argparse
import json
from pathlib import Path

from .floor import (ground as camera_ground, np, PX, FISHEYE, ODOMETRY_RADIAL,
                    LAT, FWD, CENTER, FOCAL, rays, radius)
from .loop_audit import BOXES, DOTS, rms, rotation

TRAIN = ("e70c5bbb","f28c3539")
CHECK = ("99dbb124","e2bc4744","a0a1856c","277ac2a8")
HOLDOUT = ("437a69d9","80e1fc5c","79b1c2bc","39c391d9")


def ground(uv,radial):
    if len(radial)==4:
        return camera_ground(uv,radial)
    # The regression estimates angle from observed image radius. Evaluate
    # that inverse fit in equidistant coordinates before converting to D.
    z = np.sum(((uv-CENTER)/FOCAL)**2,axis=1)
    scale = 1+z*(radial[0]+z*radial[1])
    return camera_ground(CENTER+(uv-CENTER)*scale[:,None],ODOMETRY_RADIAL)


def blender_profile(fitted):
    q = np.linspace(0.,1.11,8193)
    theta = q*(1+q*q*(fitted[0]+fitted[1]*q*q))
    design = theta[:,None]**np.arange(3,10,2)
    coeff = np.linalg.lstsq(design,q-theta,rcond=None)[0]
    error = np.max(abs(radius(theta)-q))*max(FOCAL)
    return coeff,float(error)


def compare_blender(folder):
    uv = np.indices((224,224))[::-1].reshape(2,-1).T
    report = {}
    for name,dist in (("default",ODOMETRY_RADIAL),("field",FISHEYE)):
        with np.load(folder/(name+".npz")) as data:
            np.testing.assert_allclose(data["coefficients"],dist)
            expected = data["rays"].reshape(-1,2)
            actual = rays(uv,dist)
            np.testing.assert_allclose(actual,expected,atol=1e-10,rtol=0.)
            report[name] = dict(ray_max=float(np.max(abs(actual-expected))),
                                renderer_roundtrip_px=float(data["max_error"]))
    return report


def combine(root,keys,field):
    results = []
    offset = 0
    suffix = ".npz" if field=="pairs" else "-edges.npz"
    for key in keys:
        with np.load(root/(key+suffix)) as archive:
            a = archive[field]
        if len(a):
            a[:,-1] += offset
            offset = int(a[-1,-1])+1
            results.append(a)
    return np.vstack(results)


def centered(points,group):
    count = np.maximum(1,np.bincount(group))
    means = np.column_stack([np.bincount(group,x)/count for x in points.T])
    return points-means[group]


def rigidity(pairs,radial):
    """Least-squares SE(2) fit per image pair. Do not absorb scale changes."""
    i = pairs[:,4].astype(int)
    a = centered(ground(pairs[:,:2],radial)*PX,i)
    b = centered(ground(pairs[:,2:4],radial)*PX,i)
    dot = np.bincount(i,np.sum(a*b,axis=1))
    cross = np.bincount(i,a[:,0]*b[:,1]-a[:,1]*b[:,0])
    yaw = np.arctan2(cross,dot)[i]
    c,s = np.cos(yaw),np.sin(yaw)
    return np.c_[a[:,0]*c-a[:,1]*s,a[:,1]*c+a[:,0]*s]-b


def samples(root,keys):
    a = combine(root,keys,"pairs")
    baseline = ODOMETRY_RADIAL
    for idx in (0,2):
        rays = ground(a[:,idx:idx+2],baseline)+[LAT,FWD]
        a = a[np.linalg.norm(rays*PX,axis=1)<105]
    # Freeze a single mask from the historical model for both evaluations.
    for limit in (3.,2.):
        i = a[:,4].astype(int)
        good = np.linalg.norm(rigidity(a,baseline),axis=1)<limit
        a = a[good & (np.bincount(i,good)[i]>=6)]
    return a,combine(root,keys,"tape"),combine(root,keys,"pads")


def normals(points,group):
    x,y = centered(points,group).T
    a = .5*np.arctan2(2*np.bincount(group,x*y),np.bincount(group,y*y-x*x))[group]
    return np.c_[x,y],np.c_[np.cos(a),-np.sin(a)]


def errors(data,radial):
    pairs,tape,pads = data
    left = ground(tape[:,[0,2]],radial)*PX
    right = ground(tape[:,[1,2]],radial)*PX
    center,n = normals((left+right)/2,tape[:,-1].astype(int))
    edge,perp = normals(ground(pads[:,:2],radial)*PX,pads[:,-1].astype(int))
    return (rigidity(pairs,radial),np.sum(center*n,axis=1),
            np.sum((right-left)*n,axis=1),np.sum(edge*perp,axis=1))


def fit(data):
    from scipy.optimize import least_squares
    reference = np.median(errors(data,ODOMETRY_RADIAL)[2])
    scale = np.array([.06,.03])
    def objective(w):
        movement,center,width,edge = errors(data,scale*w)
        return np.r_[movement.ravel()*.60,center*.36,width-reference,edge*1.35,w*3.]
    return least_squares(objective,[0.,0.],loss="soft_l1",f_scale=.19,
                         bounds=(-2.,2.),max_nfev=35).x*scale


def evaluate(data,radial):
    movement,center,width,edge = errors(data,radial)
    def quantiles(a):
        return np.quantile(abs(a),[.5,.9]).round(5).tolist()
    return dict(motion=quantiles(np.linalg.norm(movement,axis=1)),tape=quantiles(center),
                width_deviation=quantiles(width-np.median(width)),edge=quantiles(edge))


def replay(root,key):
    result = {}
    target = np.array([DOTS[k] for k in BOXES])*PX/310
    target -= target.mean(0)
    for name in ("sim","field"):
        report = json.loads((root/(key+name+".json")).read_bytes())
        scene = report["after"]
        labels = {z["key"]:z["center"] for z in scene["zones"]}
        if scene["loop"]["status"]!="closed" or len(scene["zones"])!=len(labels) or len(labels)!=6:
            raise ValueError("not a six-pad loop")
        observed = np.array([labels[k] for k in BOXES])*scene["side"]
        observed -= observed.mean(0)
        result[name] = round(rms(observed@rotation(observed,target)-target),5)
    return result


def audit(root):
    result = {}
    for name,keys in (("fit",TRAIN),("check",CHECK),("holdout",HOLDOUT)):
        data = samples(root,keys)
        if name=="fit":
            fitted = fit(data)
            profile,error = blender_profile(fitted)
            np.testing.assert_allclose(profile,FISHEYE,atol=.00001)
            result["coefficients"] = FISHEYE
            result["conversion_max_px"] = error
            result["blender"] = compare_blender(root/"blender")
        result[name] = dict(sessions=keys,groups=[len(np.unique(x[:,-1])) for x in data],
                            before=evaluate(data,ODOMETRY_RADIAL),map=evaluate(data,FISHEYE))
    result["zone_rms"] = {k:replay(root,k) for k in ("e70c5bbb","e2bc4744")}
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    print(json.dumps(audit(parser.parse_args().root),indent=2,allow_nan=False))
