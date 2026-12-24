"""Match two initial camera views to the painted mat; replay both controllers from identical poses."""
from pathlib import Path
from zipfile import ZipFile
import argparse
import numpy as np
import cv2
from field_recordings import load,save,records,timing
from field_trials import MatCamera,PathArc
from field_timing import CommandTiming
from drive_model import integrate
from image_follow_data import PRIOR
from evaluate_mat_drive import command,real_log,new_control,runner


def fit(cam,route,ref,path):
    blur=lambda a:cv2.resize(cv2.GaussianBlur(a,(9,9),3),(22,22),interpolation=cv2.INTER_AREA).astype(np.float32)
    photo=blur(ref)
    def desc(im):
        level=im.mean(axis=(0,1),keepdims=True)
        return (im-level)/(im.std()+20)
    target=desc(photo)
    xy=np.array([[x,y] for x,y in path if y>=85],int)
    def score(s,side,lat,angle):
        d=side*route.tangent(s,.025)
        p=route.at(s)+lat*np.array([-d[1],d[0]])
        pose=(*p,np.arctan2(d[1],d[0])+angle)
        rgb,mask=cam.render(pose)
        distance=cv2.distanceTransform(np.uint8(mask!=1),cv2.DIST_L2,3)
        error=float(np.mean(abs(desc(blur(rgb))-target)))+.017*float(np.mean(np.minimum(35,distance[xy[:,1],xy[:,0]])))
        return error,list(map(float,pose)),(s,side,lat,angle)
    best=None
    for s in np.linspace(0.,route.length,56,endpoint=False):
        for d in (1,-1):
            for lat in (-.06,0.,.06):
                for a in (-.65,-.30,0.,.30,.65):
                    v=score(s,d,lat,a)
                    if best is None or v[0]<best[0]:best=v
    for ds,dl,da in ((.022,.027,.16),(.009,.012,.07)):
        ss,side,l,a=best[2]
        for s in (ss-ds,ss,ss+ds):
            for ll in (l-dl,l,l+dl):
                for aa in (a-da,a,a+da):
                    v=score(s,side,ll,aa)
                    if v[0]<best[0]:best=v
    return best


def run(out):
    cv2.setNumThreads(1)
    profile=load(PRIOR)
    cam=MatCamera(profile);route=PathArc(cam.layout["outer_points"],True)
    r=records(real_log());frames,_,pairs=timing(r);byid={f["frame"]:f for f in frames}
    results=[]
    models={n:runner(out,n) for n in ("released","steering")}
    with ZipFile(real_log().parent/r[0]["clip_file"]) as z:
        for i in (120,665):
            im=cv2.imdecode(np.frombuffer(z.read("frames/%08d.png"%i),np.uint8),1)[:,:,::-1]
            error,start,params=fit(cam,route,im,byid[i]["track_observation"]["path"])
            matched=cam.render(start)[0]
            cv2.imwrite(str(out/("incident_%d.jpg"%i)),np.hstack((im,matched))[:,:,::-1])
            for scale in (1.,.87):
                dyn=dict(profile["drive"])
                if scale!=1:
                    dyn["left_gain"]=scale;dyn["time_constant_s"]=.19
                for name,net in models.items():
                    ctl=new_control(name,out);vel=(0.,0.);start_time=0.;clock=CommandTiming()
                    pose=dict(zip(("x","y","yaw"),start));trace=[];left=right=0;last=False;lost=0
                    for n in range(82):
                        rgb,mask=cam.render(tuple(pose.values()),yaw_rate=(vel[1]-vel[0])/dyn["effective_track_separation_m"])
                        dt,delay=pairs[(i-1+n)%len(pairs)]
                        pair=command(ctl,net,rgb,.40,start_time+delay,start_time) or (0.,0.)
                        left+=int(pair[1]>pair[0]+.005);right+=int(pair[0]>pair[1]+.005)
                        seen=bool((mask==1).sum()>=24);lost+=int(last and not seen);last=seen
                        trace.append([start_time,pose["x"],pose["y"],pose["yaw"],int(seen),*pair])
                        clock.submit(start_time,delay,pair)
                        for duration,applied in clock.advance(start_time+dt):pose,vel=integrate(pose,vel,*applied,duration,dyn)
                        start_time+=dt
                    results.append(dict(frame=i,initial_pose=start,initial_match_score=error,model=name,drive_gain=scale,visible_to_absent=lost,
                                        left=left,right=right,frames_without_ink=sum(not q[4] for q in trace),trace=trace))
    save(out/"incident_trials.json",dict(source="camera-to-simulator image fit, unmeasured chassis dynamics",trials=results))
    print([(q["frame"],q["model"],q["drive_gain"],q["visible_to_absent"]) for q in results],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("out",type=Path);run(p.parse_args().out)
