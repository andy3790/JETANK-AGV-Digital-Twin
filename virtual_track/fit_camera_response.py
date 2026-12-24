"""Fit one shared display response on matched floor regions, not per-image filters.

The two reference views are fitting data, not held-out evaluation. The phone
texture, illumination and camera response are confounded; this is an appearance
approximation, not a measured sensor/ISP model.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from analyze_reference import read_image
from camera_effects import inverse_pixels,blur,sensor_response,write_jpeg
from fit_reference_pose import optimize

ROOT=Path(__file__).resolve().parent


def erode(mask,radius=3):
    out=mask.copy()
    padded=np.pad(mask,radius,constant_values=False)
    for dy in range(radius*2+1):
        for dx in range(radius*2+1):out&=padded[dy:dy+mask.shape[0],dx:dx+mask.shape[1]]
    return out


def regions(folder,record,real):
    model=record['camera'];rx,ry=inverse_pixels(model)
    world=np.asarray(model['world_from_camera_blender'])
    rays=np.stack([rx,-ry,-np.ones_like(rx)],-1)@world[:3,:3].T
    rays/=np.linalg.norm(rays,axis=2,keepdims=True)
    depth=np.load(folder/record['files']['range_depth'])
    xyz=world[:3,3]+rays*depth[...,None]
    mat=(abs(xyz[...,2]-.003)<.001)&(abs(xyz[...,0])<.49)&(abs(xyz[...,1])<.49)
    sem=read_image(folder/record['files']['semantic_mask'])[...,0]
    a=real.astype(float);lum=a@np.array([.299,.587,.114]);chroma=a.max(2)-a.min(2)
    neutral=chroma<32
    masks={'paper':mat&(sem==0)&(lum>135)&neutral,
           'track':mat&(sem==1)&(lum<110)&neutral,
           'green':mat&(sem==3)&(a[...,1]>a[...,0]+20)&(a[...,1]>a[...,2]+15),
           'purple':mat&(sem==3)&(a[...,2]>a[...,1]+20)&(a[...,0]>a[...,1]+4),
           'carpet':(abs(xyz[...,2])<.001)&(~mat)&(sem==0)&(lum>60)&(lum<170)&neutral}
    return {name:erode(mask) for name,mask in masks.items() if erode(mask).sum()>30}


def preprocess(clean,settings):
    a=clean.astype(float);h,w=a.shape[:2];y,x=np.mgrid[:h,:w]
    r2=(((x+.5-w/2)/(w/2))**2+((y+.5-h/2)/(h/2))**2)/2
    a=blur(a,settings['center_blur_sigma_px']);edge=blur(a,settings['edge_blur_sigma_px'])
    a=a*(1-r2[...,None])+edge*r2[...,None]
    a+=settings['sharpen_amount']*(a-blur(a,1))
    return np.clip(a,0,255),r2


def response(a,r2,p):
    gamma,black,saturation,vignette=p[:4]
    a=(a/255)**gamma*255+black
    a*=p[4:7]
    a*=1-vignette*r2[...,None]**1.2
    lum=a@np.array([.299,.587,.114])
    return lum[...,None]+saturation*(a-lum[...,None])


def fit(folder,config):
    records=[json.loads(l) for l in (folder/'labels.jsonl').read_text().splitlines()]
    groups=[]
    for record in records:
        real=read_image(ROOT.parent/record['real_reference'])
        clean=read_image(folder/record['files']['clean_image'])
        a,r2=preprocess(clean,config['camera_response'])
        for name,mask in regions(folder,record,real).items():
            indices=np.flatnonzero(mask);indices=indices[np.linspace(0,len(indices)-1,min(600,len(indices))).astype(int)]
            groups.append((record['id'],name,a.reshape(-1,3)[indices],r2.ravel()[indices],real.reshape(-1,3)[indices].astype(float)))
    def residual(p):
        # Each material/view gets equal weight, so white paper does not swamp ink.
        # Robust residual keeps local shadows and uncertain registration from
        # dictating the global camera curve.
        parts=[]
        for view,name,a,r2,b in groups:
            e=response(a,r2,p)-b
            e=np.sign(e)*np.sqrt(2*15*(np.sqrt(1+(e/15)**2)-1)*15)
            parts.extend(e.ravel()/np.sqrt(len(e)))
        # Prefer moderate saturation/gains; these priors avoid colour overfitting.
        parts.extend((p-np.array([1.,0.,1.,.15,1.,1.,1.]))*np.array([12,.2,12,10,22,22,22]))
        return np.array(parts)
    p=optimize(residual,[1,0,1,.15,1,1,1],[.70,-18,.65,.03,.70,.70,.70],[1.35,28,1.55,.42,1.35,1.35,1.35])
    settings={**config['camera_response'],'profile':'pjt8_photo_response_v2','tone_gamma':float(p[0]),'input_black_dn':0.,
              'contrast':1.,'black_level_dn':float(p[1]),'saturation':float(p[2]),'vignette_strength':float(p[3]),
              'exposure_ev':0.,'white_balance_rgb':p[4:7].tolist()}
    report={'status':'shared_appearance_fit_not_sensor_calibration','settings':settings,'regions':[],
            'source_render':str(folder.relative_to(ROOT)),
            'limitations':'Fitting residuals on two manually aligned views. Not held-out accuracy or a sim-to-real driving score.'}
    for view,name,a,r2,b in groups:
        pred=response(a,r2,p)
        report['regions'].append({'view':view,'region':name,'sampled_pixels':len(a),'real_rgb_median':np.median(b,0).tolist(),
                                  'fitted_rgb_median':np.median(pred,0).tolist(),'median_absolute_rgb_error_dn':float(np.median(abs(pred-b)))})
    return settings,report


def main():
    parser=argparse.ArgumentParser();parser.add_argument('renders',type=Path);parser.add_argument('--apply',action='store_true')
    args=parser.parse_args();config=json.loads((ROOT/'config.json').read_text())
    settings,report=fit(args.renders.resolve(),config)
    (ROOT/'calibration/appearance_fit_v2.json').write_text(json.dumps(report,indent=2)+'\n')
    if args.apply:
        config['camera_response']=settings
        (ROOT/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    preview=ROOT/'calibration/response_preview';preview.mkdir(exist_ok=True)
    for record in [json.loads(l) for l in (args.renders/'labels.jsonl').read_text().splitlines()]:
        clean=read_image(args.renders/record['files']['clean_image'])
        write_jpeg(preview/(record['id']+'.jpg'),sensor_response(clean,settings,record['frame_seed']),config['jpeg'])
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
