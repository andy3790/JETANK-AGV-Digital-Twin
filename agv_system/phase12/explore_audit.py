"""Offline, independent checks for a clockwise yellow-to-yellow straight exploration."""
import argparse
from ast import literal_eval
import json
from math import hypot
from pathlib import Path
from statistics import median
from .course import plan,inside
from .floor import distinct
from .approach import FrontTrip
from ..phase11.field_plan import topic


def require(ok,message):
    if not ok:
        raise ValueError(message)


def audit(folder,tag,overhead):
    topic(tag)
    def read(ext):
        return (folder/(tag+ext)).read_text(encoding="utf8")
    route = json.loads(read(".route"))
    require(route["plan"]==dict(run=tag,red="STRAIGHT",green="STRAIGHT")
            and route["direction"]=="cw" and route["goal"]=="home","route")
    gui = [json.loads(line) for line in read(".jsonl").splitlines()]
    actions = [r for r in gui if r[1] in ("RESERVE","START")]
    require([r[1] for r in actions]==["RESERVE","START"] and
            [r[2]["phase"] for r in actions]==["ready","reserved"],"actions")
    states = [r[2] for r in gui if r[1]=="GUI"]
    phases = [s["phase"] for s in states]
    require(phases in (["ready","reserved","driving","stopping","arrived"],
                       ["ready","reserved","driving","stopping","verifying","arrived"]),"sequence")
    spec = plan("home",direction="cw")
    for _,event,state,preview,*_ in gui:
        if event in ("GUI","RESERVE","START","DATA"):
            require(state["live"] and state["onboard"] and state["run"]==tag
                    and state["session"]==route["camera_session"] and preview==spec,"scope")
            if state["phase"]!="ready":
                require(state["spec"]==spec and state["cruise"]==route["cruise"],"changed")
    require(states[-1]["zero"] is True and states[-1]["reason"]==read(".done").strip()=="finish","end")
    count,seconds=read(".rest").split()
    require(int(count)>=6 and .4<=float(seconds)<=2.5,"rest")
    lines = read("-motor.log").splitlines()
    def series(prefix):
        item, = [line[len(prefix):] for line in lines if line.startswith(prefix)]
        return literal_eval(item)
    trace = series("TRACE ")
    require(trace[0][:2]==("stop_returned","startup") and trace[-1][:2]==("stop_returned","worker_exit")
            and trace[-1][5:7]==(0.,0.),"zero")
    commands=trace[1:-1]
    profile=series("PROFILE ")
    trip=FrontTrip("home",route["cruise"],clockwise=True)
    for cmd,(i,cap,color,arm,t) in zip(commands,profile,strict=True):
        require(cmd[:3]==("set_motors_returned","fresh_command",i) and cmd[4]<=cmd[7]
                and 0<max(cmd[5:7])<=cap<=route["cruise"],"command")
        require(trip.observe(t,color,arm)=="seen","early terminal")
        trip.applied(cmd[5:7])
    require(tuple(trip.exits.keys()) and all(c in trip.exits for c in trip.order)
            and trip.forks=={"red","green"},"marker sequence")
    floor=json.loads((folder/"last-floor.json").read_bytes())
    require(floor["frames"]==next(r[4] for r in gui if r[1]=="GUI" and r[2]["phase"]=="arrived"),
            "frame mismatch")
    zones=distinct(floor["zones"])
    require(sorted(z["key"] for z in zones)==sorted(("red","blue","purple","green","orange","home")),
            "unexpected zones")
    points=[json.loads(line)[2] for line in overhead.read_text().splitlines()]
    # Independent screen corridors. Never expose these checks to motion or the mapper.
    gates=[lambda x,y:x>850 and y>475,lambda x,y:x<610 and y>490,
           lambda x,y:x<470 and y<435,lambda x,y:x<520 and y<170,
           lambda x,y:x>655 and y<165,lambda x,y:inside("home",(x,y))]
    step=streak=0
    for p in points:
        if step==len(gates):
            break
        streak=streak+1 if p and gates[step](*p) else 0
        if streak>=3:
            step+=1
            streak=0
    require(step==len(gates) and all(inside("home",p) for p in points[-10:]),"overhead")
    def center(tail):
        return [median(p[i] for p in tail if p) for i in (0,1)]
    start,end=center(points[:30]),center(points[-10:])
    return dict(tag=tag,phases=phases,seconds=round(trace[-1][4]-commands[0][4],3),
                commands=len(commands),peak=max(max(c[5:7]) for c in commands),
                last=commands[-1][5:7],zero=trace[-1][5:7],start=start,end=end,
                displacement_px=round(hypot(end[0]-start[0],end[1]-start[1]),1),
                frames=floor["frames"],flow=floor["flow"],gaps=floor["lost"],
                observed_cells=floor["coverage"],zones=[z["key"] for z in zones])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("tag")
    p.add_argument("overhead",type=Path)
    print(json.dumps(audit(**vars(p.parse_args())),indent=2))
