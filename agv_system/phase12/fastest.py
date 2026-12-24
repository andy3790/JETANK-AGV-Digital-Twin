"""Travel times on the printed course. Also imported by the isolated motor worker."""
from heapq import heappop, heappush
if __package__:
    from .turn import estimate_seconds, PWM
    from ..phase11.lap_window import valid_cruise
else:
    from turn import estimate_seconds, PWM
    from lap_window import valid_cruise

PADS = ("home","orange","green","purple","blue","red")
# Seconds at PWM .75, rounded from the two full laps. Spur costs are estimates.
LINKS = (("home","orange",4.9,7.9), ("orange","green",6.6,4.9),
         ("green","purple",4.,3.4), ("purple","blue",4.,3.7),
         ("blue","red",3.,3.2), ("red","home",7.,5.2),
         ("green","inner",2.6,2.5), ("inner","purple",2.7,2.4),
         ("red","outer",4.,3.6), ("outer","home",4.1,3.5))
ROAD_SETUP = 9.  # cold start once (8.92 and 9.06 s on the vehicle)
HANDOFF = 1.6  # median post-turn rest, echo and new road frames (motor double)


def pad_order(direction):
    if direction not in ("cw","ccw"):
        raise ValueError("heading")
    return (PADS[1:] if direction=="ccw" else PADS[:0:-1])+("home",)


def closures(blocked):
    """A physical blockage also closes the reverse representation of that strip."""
    closed = set()
    for key in blocked:
        if not isinstance(key,str):
            raise ValueError("block")
        parts = key.split("-")
        if len(parts)!=2:
            raise ValueError("block")
        a,b = parts
        a = "home" if a=="start" else a
        match = next((x+"-"+y for x,y,_,_ in LINKS if (a,b) in ((x,y),(y,x))),None)
        if not match:
            raise ValueError("unknown strip")
        closed.add(match)
    return sorted(closed)


def fastest(goal, heading, cruise, blocked=(), origin="home", rolling=False, ceiling=1.):
    if (heading not in ("cw","ccw") or origin not in PADS or goal==origin
            or goal not in PADS+("inner","outer") or not valid_cruise(cruise)
            or not valid_cruise(ceiling) or ceiling<cruise):
        raise ValueError("destination, heading or speed")
    closed = closures(blocked)
    candidates = []
    for direction in ("cw","ccw"):
        pivot = None
        cost = 0. if rolling else ROAD_SETUP
        if direction != heading:
            if ceiling < PWM:
                continue
            secs,pivot = min((estimate_seconds(180,k),k) for k in ("LEFT","RIGHT"))
            cost += secs + HANDOFF + (ROAD_SETUP+1. if rolling else 0.)
        todo = [(cost,(origin,))]
        while todo:
            score,path = heappop(todo)
            here = path[-1]
            if here==goal:
                candidates.append((score,bool(pivot),path,direction,pivot))
                break
            for a,b,fwd,back in LINKS:
                if a+"-"+b in closed:
                    continue
                x,y,t = (a,b,fwd) if direction=="ccw" else (b,a,back)
                if x==here and y not in path:
                    heappush(todo,(score+t*.75/cruise,path+(y,)))
    if not candidates:
        raise ValueError("no route")
    score,_,path,direction,pivot = min(candidates)
    cw = direction=="cw"
    return dict(mode="fastest",goal=goal,heading=heading,direction=direction,
                origin=origin,cruise=cruise,ceiling=ceiling,blocked=closed,
                pivot=pivot,seconds=round(score,2),path=list(path),
                green=("RIGHT" if cw else "LEFT") if "inner" in path else "STRAIGHT",
                red=("LEFT" if cw else "RIGHT") if "outer" in path else "STRAIGHT")


def checked_fastest(data):
    if not isinstance(data.get("blocked"),list):
        raise ValueError("blocked strips")
    spec = fastest(data.get("goal"),data.get("heading"),data.get("cruise"),
                   data["blocked"],data.get("origin"),ceiling=data.get("ceiling"))
    if data!=spec:
        raise ValueError("route mismatch")
    return spec
