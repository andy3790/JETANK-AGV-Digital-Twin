"""Offline comparison of the two loop19 trials. Never imported by the panel."""
import argparse
from ast import literal_eval
import json
from pathlib import Path

from .floor import PX, closure, cv2, np
from .mat import DOTS


def check(condition, message):
    if not condition:
        raise ValueError(message)


def screen_to_tile(points, h):
    z = np.c_[points,np.ones(len(points))]@h.T
    return z[:,:2]/z[:,2:]


def rotation(source,target):
    """Fit only heading, preserving both scale and handedness."""
    u,_,v = np.linalg.svd(source.T@target)
    return u@np.diag([1.,np.linalg.det(u@v)])@v


def rms(diff):
    return float(np.mean(np.sum(diff**2,axis=1))**.5)


# Loose search regions only for the fixed, independent 1280x720 evaluation camera.
BOXES = dict(orange=(560,5,780,135),green=(275,130,465,265),purple=(240,360,450,547),
             blue=(422,535,647,717),red=(782,500,1010,710),home=(910,210,1120,375))


def reference(folder,tag):
    def image(which):
        a = cv2.imread(str(folder/(tag+which+".jpg")))
        check(a is not None and a.shape==(720,1280,3),"reference frame")
        return a
    # Home is behind the chassis in the departure reference.
    ref = image("first")
    ref[:,850:] = image("free")[:,850:]
    _,s,v = cv2.split(cv2.cvtColor(ref,cv2.COLOR_BGR2HSV))
    centers = []
    for left,top,right,bottom in BOXES.values():
        mask = ((s>=78)&(v>50))[top:bottom,left:right]
        _,lab,stats,_ = cv2.connectedComponentsWithStats(mask.astype('uint8'))
        y,x = np.where(np.isin(lab,1+np.flatnonzero(stats[1:,4]>260)))
        check(len(x)>4500,"missing pad")
        centers.append([left+(x.max()+x.min())/2,top+(y.max()+y.min())/2])
    target = np.array([DOTS[k] for k in BOXES])*PX/310.
    h = cv2.findHomography(np.array(centers),target,0)[0]
    labels = screen_to_tile(centers,h)
    check(rms(labels-target)<6,"camera calibration")
    lines = [json.loads(n) for n in (folder/(tag+".jsonl")).read_text().splitlines()]
    log = np.array([[t,*p] for t,_,p in lines if p])
    dt = np.diff(log[:,0])
    check(len(log)>180 and dt.min()>0 and dt.max()<.45,"tracking gap")
    endpoints = np.stack([np.median(log[:45,1:],0),np.median(log[-45:,1:],0)])
    stats = dict(lost=len(lines)-len(log),maximum_interval=round(float(dt.max()),3),
                 start=endpoints[0].tolist(),end=endpoints[1].tolist(),
                 centers=centers,calibration_rms=rms(labels-target))
    return log[:,0],screen_to_tile(log[:,1:],h),labels,stats


def verify(folder,tag,direction,report):
    def read(ext):
        return (folder/(tag+ext)).read_text(encoding="utf8")
    route = json.loads(read(".route"))
    check(route["plan"]==dict(run=tag,red="STRAIGHT",green="STRAIGHT")
          and route["direction"]==direction==report["direction"] and route["goal"]=="home"
          and route["cruise"]==.75,"route")
    data = [json.loads(row) for row in read(".jsonl").splitlines()]
    check([r[2]["phase"] for r in data if r[1] in ("RESERVE","START")]==["ready","reserved"],"start")
    states = [r[2] for r in data if r[1]=="GUI"]
    check(all(s["session"]==route["camera_session"] and s["onboard"] and s["run"]==tag
              for s in states),"session")
    check(states[-1]["zero"] is True and states[-1]["phase"]=="arrived"
          and states[-1]["reason"]==read(".done").strip()=="finish","arrival")
    frames,duration = read(".rest").split()
    check(int(frames)>=6 and .4<=float(duration)<=2.5,"rest")
    trace, = [literal_eval(s[6:]) for s in read("-motor.log").splitlines() if s.startswith("TRACE ")]
    check(trace[0][:2]==("stop_returned","startup") and trace[-1][:2]==("stop_returned","worker_exit")
          and trace[-1][5:7]==(0.,0.),"motor zero")
    for cmd in trace[1:-1]:
        check(cmd[:2]==("set_motors_returned","fresh_command") and cmd[4]<=cmd[7]
              and 0<max(cmd[5:7])<=.75,"motor command")
    return dict(commands=len(trace)-2,seconds=round(trace[-1][4]-trace[1][4],3),
                peak=max(max(c[5:7]) for c in trace[1:-1]),last=list(trace[-2][5:7]))


def audit(root,direction):
    tag = "loop19"+direction
    folder = root/"study19"
    report = json.loads((folder/(tag+"-closure.json")).read_text())
    motors = verify(folder,tag,direction,report)
    raw = np.array(report["raw"])
    before,after = report["before"],report["after"]
    match = after["loop"]
    check(before["frames"]==after["frames"]==len(raw) and after["lost"]==0 and
          before["idx"]==after["idx"] and report["scale"]==PX,"tile coverage")
    original = raw[:,2:]
    # Only the in-flight front-camera measurement is used by the solver.
    # Evaluate the withheld peak separately. Do not overwrite the actual map.
    corrected = closure.adjust(original,match["offset"],match["degrees"])
    applied = match["status"]=="closed"
    if applied:
        np.testing.assert_allclose(corrected,report["corrected"])
    else:
        check(match["status"]=="weak_match" and match["score"]>.85 and match["margin"]>.10
              and before["texture"]==after["texture"] and "corrected" not in report,"not a replay candidate")
    t,top,pads,screen = reference(root,tag)
    start = np.median(top[:45],axis=0)
    top -= start
    end = np.median(top[-45:],axis=0)
    rel = original[:,:2]-original[0,:2]
    # No clock stretching. Synchronize once at 7 map pixels of initial motion.
    epoch = t[np.argmax(np.linalg.norm(top,axis=1)>=7)]
    origin = raw[np.argmax(np.linalg.norm(rel,axis=1)>=7),1]
    times = raw[:,1]-origin+epoch
    check(times[0]>t[0] and times[-1]<t[-1] and np.all(np.diff(times)>0),"clock range")
    actual = np.stack([np.interp(times,t,a) for a in top.T],axis=1)
    # Same heading from the first 42 samples for both paths. A second
    # orientation-independent shape score lets the initial heading vary.
    align = rotation(rel[:42],actual[:42])
    def measure(pose,tile):
        work = (pose[:,:2]-original[0,:2])@align
        stats = dict(end_error=float(np.linalg.norm(work[-1]-end)),
                     path_rms=rms(work-actual),shape_rms=rms(work@rotation(work,actual)-actual),
                     gap=float(np.linalg.norm(work[-1])))
        if tile:
            zones = {z["key"]:z["center"] for z in tile["zones"]}
            check(len(zones)==len(tile["zones"])==6,"zone count")
            measured = np.array([zones[k] for k in BOXES])*tile["side"]
            a,b = measured-measured.mean(0),pads-pads.mean(0)
            stats["zone_rms"] = rms(a@rotation(a,b)-b)
        return stats,work
    first,a = measure(original,before)
    second,b = measure(corrected,after if applied else None)
    result = dict(run=tag,applied=applied,frames=len(raw),flow=before["flow"],motor=motors,
                  overhead=screen,match=match,measured_gap=float(np.linalg.norm(end)),
                  before=first,after=second,
                  reduction={k:100*(1-second[k]/first[k]) for k in second if k!="gap"})
    curves = dict((k,(value+start).round(2).tolist())
                  for k,value in (("top",actual),("before",a),("after",b)))
    return result,curves


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    args = parser.parse_args()
    for d in ("cw","ccw"):
        record,curves = audit(args.root,d)
        print(json.dumps(record,allow_nan=False))
