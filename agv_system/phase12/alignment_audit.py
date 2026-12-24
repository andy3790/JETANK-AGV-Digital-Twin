"""Independent overhead scoring for the paired on-vehicle field recordings."""
import argparse
from ast import literal_eval
import json
from pathlib import Path

from .loop_audit import (BOXES, DOTS, PX, check, closure, cv2, np, reference,
                         rms, rotation, screen_to_tile, verify)


def yaw(e,tag,h):
    # Estimate the two orthogonal chassis axes on the independently rectified mat.
    data=np.load(e/(tag+'body.npz'))
    log={i:(t,p) for t,i,p in map(json.loads,(e/(tag+'.jsonl')).read_text().splitlines())}
    trace=[]
    for (i,x,y),img in zip(data['index'],data['images']):
        t,p=log[i]
        center=h@[*p,1]
        u,v=center[:2]/center[2]
        mat=np.array([[1,0,65-u],[0,1,65-v],[0,0,1]])@h@np.array([[2,0,x],[0,2,y],[0,0,1]])
        tile=cv2.warpPerspective(img,mat,(130,130),borderValue=200)
        dark=cv2.morphologyEx((tile<46).astype('uint8'),cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(11,11)))
        dark=cv2.GaussianBlur(dark.astype('f'),(7,7),1.5)
        dx=cv2.Sobel(dark,cv2.CV_32F,1,0)
        dy=cv2.Sobel(dark,cv2.CV_32F,0,1)
        mag=np.hypot(dx,dy)
        val=(dx+1j*dy)/np.maximum(.001,mag)
        m=(mag*val**4).sum()/max(1,mag.sum())
        trace.append([t,np.angle(m)/4,abs(m)])
    a=np.array(trace)
    tm,axis,conf=a.T
    # Resolve each of the four possible headings with coarse direction of travel.
    logpts=np.array([[t,*p] for _,(t,p) in log.items() if p])
    xy=screen_to_tile(logpts[:,1:],h)
    def sample(t):
        return np.c_[[np.interp(t,logpts[:,0],q) for q in xy.T]].T
    motion=sample(tm+.88)-sample(tm-.88)
    moving=np.linalg.norm(motion,axis=1)>10
    travel=np.unwrap(np.arctan2(motion[moving,0],-motion[moving,1]))
    heading=np.interp(tm,tm[moving],travel)
    axis+=np.rint((heading-axis)/(np.pi/2))*np.pi/2
    good=(conf>=.08)&(abs(axis-heading)<np.deg2rad(20))
    check(good.any(),"no clear orientation")
    yaw=np.interp(tm,tm[good],axis[good])
    yaw=np.array([np.median(yaw[max(0,i-2):i+3]) for i in range(len(yaw))])
    check(good.mean()>.75,"ambiguous chassis axes")
    return tm,yaw,good

def clock_origin(folder, tag, t, top):
    """Align motion onset once, using the track commands, never the map fit."""
    log = (folder/(tag+"-motor.log")).read_text()
    trace, = [literal_eval(row[6:]) for row in log.splitlines() if row.startswith("TRACE ")]
    commands = np.asarray([r[4:7] for r in trace[1:-1]])
    distance = np.cumsum(np.diff(commands[:,0])*commands[:-1,1:].mean(1))*.183*PX
    distance_top = np.linalg.norm(top-np.median(top[:45],0),axis=1)
    # A single shift on the two monotonic clocks, no scale or drift fitting.
    return t[np.flatnonzero(distance_top>=7)[0]]-commands[1+np.flatnonzero(distance>=7)[0],0]


def evaluate(root, direction):
    tag = {"cw":"align22bcw","ccw":"align22entryccw"}[direction]
    ref = tag if direction=="cw" else tag+"ref"
    folder = root/"study22"
    live,paired = [json.loads((folder/(tag+"-"+key+".json")).read_text())
                   for key in ("closure","compare")]
    motor = verify(folder,tag,direction,live)
    t,top,pads,screen = reference(root,ref)
    h = cv2.findHomography(np.array(screen["centers"]),np.array([DOTS[k] for k in BOXES])*PX/310.,0)[0]
    tm,angles,good = yaw(root,ref,h)
    raw = np.asarray(live["raw"])
    times = raw[:,1]+clock_origin(folder,tag,t,top)
    check(t[0]<times[0]<times[-1]<t[-1] and np.all(np.diff(times)>0),"timing")
    check(tm[0]<=times[0] and tm[-1]>=times[-1] and np.diff(tm).max()<.45,"body coverage")
    actual = np.column_stack([np.interp(times,t,col) for col in top.T])
    heading = np.interp(times,tm,angles)
    check(5.6<(heading[-1]-heading[0])*(1 if direction=="cw" else -1)<6.9,"full turn")
    screen.update(heading_samples=int(good.sum()),heading_total=len(good),
                  reference_gap=float(np.linalg.norm(actual[0]-actual[-1])),
                  reference_degrees=float(np.degrees(heading[-1]-heading[0])))
    # The body frame and yaw origin are fixed once, shared by all estimators.
    def measure(pose,scene):
        work = (pose[:,:2]-pose[0,:2])@closure.rotate(heading[0]).T
        theta = pose[:,2]-pose[0,2]-(heading-heading[0])
        err = np.degrees(np.arctan2(np.sin(theta),np.cos(theta)))
        diff = work-(actual-actual[0])
        zones = {z["key"]:z["center"] for z in scene["zones"]}
        check(len(zones)==len(scene["zones"])==6,"unique pads")
        observed = np.array([zones[key] for key in BOXES])*scene["side"]
        a,b = observed-observed.mean(0),pads-pads.mean(0)
        stats = dict(path_rms=rms(diff),yaw_rms=float(np.mean(err**2)**.5),
                     end_error=float(np.linalg.norm(diff[-1])),yaw_end=float(abs(err[-1])),
                     zone_rms=rms(a@rotation(a,b)-b))
        return stats,(work+actual[0]).round(2).tolist()

    stats = dict(run=tag,motor=motor,overhead=screen,frames=len(raw),aligned=live["before"]["aligned"])
    curves = dict(top=actual.round(2).tolist())
    for key,trial in (("legacy",paired["legacy"]),("lens",paired["lens"]),("live",live)):
        source = np.asarray(trial["raw"])
        np.testing.assert_array_equal(raw[:,:2],source[:,:2])
        match = trial["after"]["loop"]
        check(match["status"]=="closed" and trial["scale"]==PX and not trial["before"]["lost"]
              and len(raw)==trial["before"]["frames"]==trial["after"]["frames"],"closure")
        corrected = closure.adjust(source[:,2:],match["offset"],match["degrees"])
        np.testing.assert_allclose(corrected,trial["corrected"])
        part = stats[key] = dict(match=match,overlap=trial.get("overlap",paired["live_overlap"]))
        part["raw"],curves[key] = measure(source[:,2:],trial["before"])
        part["closed"],curves[key+"_closed"] = measure(corrected,trial["after"])
    return stats,curves


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    args = parser.parse_args()
    for d in ("ccw","cw"):
        print(json.dumps(evaluate(args.root,d)[0],allow_nan=False))
