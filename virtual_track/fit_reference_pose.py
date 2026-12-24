"""Estimate capture pose from annotated map landmarks; not intrinsic calibration.

All estimates are conditional on the assumed 1 m map and current lens model.
Only numpy (bundled with Blender) is needed. Annotations use original 224x224 pixels.
"""
import json
import math
from pathlib import Path
import numpy as np
from reference_map import MARKERS,world
from camera_effects import model_from_config

ROOT=Path(__file__).resolve().parent
VIEWS=[
 {'name':'green','file':'dataset_xy_test/xy_027_049_eedf7e28-d99f-11f1-86b3-00a5547a39c4.jpg',
  'marker':'green','uv':[[50.3,71.0],[117.5,65.0],[122.0,151.0],[12.5,139.0]],'initial_pose':[-.34,.04,math.pi/2]},
 {'name':'purple','file':'dataset_xy_test/xy_051_049_00e1f722-d9a0-11f1-86b3-00a5547a39c4.jpg',
  'marker':'purple','uv':[[161.0,89.0],[65.0,95.0],[82.0,52.0],[137.0,51.0]],'initial_pose':[-.34,.05,-math.pi/2]},
]


def projection(points,pose,height,pitch,model):
    x,y,yaw=pose;c,s=np.cos(yaw),np.sin(yaw);cp,sp=np.cos(pitch),np.sin(pitch)
    d=np.c_[np.asarray(points)[:,0]-x,np.asarray(points)[:,1]-y,np.full(len(points),.003-height)]
    right=np.array([s,-c,0.]);down=np.array([-sp*c,-sp*s,-cp]);forward=np.array([cp*c,cp*s,-sp])
    px,py,pz=d@right,d@down,d@forward
    radius=np.hypot(px,py);theta=np.arctan2(radius,pz)
    t2=theta*theta;k1,k2,k3,k4=model['distortion']
    scale=theta*(1+k1*t2+k2*t2**2+k3*t2**3+k4*t2**4)/np.maximum(radius,1e-12)
    return np.c_[model['cx']+model['fx']*px*scale,model['cy']+model['fy']*py*scale]


def optimize(function,initial,lower,upper,iterations=200):
    p=np.asarray(initial,dtype=float);damping=.01
    for iteration in range(iterations):
        residual=function(p);loss=residual@residual
        jac=np.empty((len(residual),len(p)))
        for k in range(len(p)):
            step=1e-5;shift=p.copy();shift[k]+=step
            jac[:,k]=(function(shift)-residual)/step
        diagonal=np.maximum(np.diag(jac.T@jac),1)
        dp=np.linalg.solve(jac.T@jac+damping*np.diag(diagonal),-jac.T@residual)
        candidate=np.clip(p+dp,lower,upper);r=function(candidate)
        if r@r<loss:
            p=candidate;damping=max(1e-8,damping/2)
            if np.linalg.norm(dp)<1e-8:break
        else:damping=min(1e8,damping*4)
    return p


def fit(config):
    model=model_from_config(config,config['camera'])
    side=config['track']['map_side_m']
    points={name:np.array([world(p,side) for p in corners]) for name,corners,color in MARKERS}
    def residual(p):
        return np.concatenate([(projection(points[v['marker']],p[2+3*i:5+3*i],p[0],p[1],model)-np.array(v['uv'])).ravel() for i,v in enumerate(VIEWS)])
    initial=[config['camera']['height_m'],math.radians(config['camera']['pitch_down_deg'])]+[a for v in VIEWS for a in v['initial_pose']]
    lower=[.06,math.radians(15)]+[-1,-1,-math.pi*2]*len(VIEWS)
    upper=[.50,math.radians(80)]+[1,1,math.pi*2]*len(VIEWS)
    fit=optimize(residual,initial,lower,upper)
    views=[]
    for i,v in enumerate(VIEWS):
        pose=fit[2+3*i:5+3*i]
        predicted=projection(points[v['marker']],pose,fit[0],fit[1],model)
        # Baseline comparison re-fits XY/yaw with the old camera, so improvement
        # is not attributed to an arbitrary initial position mismatch.
        def old_res(p):return (projection(points[v['marker']],p,initial[0],initial[1],model)-np.array(v['uv'])).ravel()
        oldpose=optimize(old_res,pose,[-1,-1,-math.pi*2],[1,1,math.pi*2])
        views.append({**v,'world_xy_m':points[v['marker']].tolist(),'camera_xy_yaw':pose.tolist(),
                      'old_camera_xy_yaw':oldpose.tolist(),'predicted_uv':predicted.tolist(),
                      'reprojection_rms_px':float(np.sqrt(np.mean(np.sum((predicted-v['uv'])**2,axis=1)))),
                      'old_camera_reprojection_rms_px':float(np.sqrt(np.mean(old_res(oldpose)**2)*2))})
    report={'status':'manual_landmark_pose_fit_not_metric_calibration','assumed_map_side_m':side,
            'height_m':float(fit[0]),'pitch_down_deg':float(np.degrees(fit[1])),
            'old_height_m':initial[0],'old_pitch_down_deg':float(np.degrees(initial[1])),
            'lens_fixed':model,'views':views,
            'limitations':'8 manually picked coloured-marker corners in 2 images. Same data used for fitting and fit residuals. Map scale/lens/model/folds confound mounting estimates; not a held-out accuracy claim.'}
    (ROOT/'calibration/pose_fit_v2.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    return report


if __name__=='__main__':
    cfg=json.loads((ROOT/'profiles/jetank_v1.json').read_text(encoding='utf-8'))
    print(json.dumps(fit(cfg),indent=2))
