"""Route topology. Legacy overhead rectangles are only used by the recording fixture."""
from heapq import heappop, heappush
from math import hypot
from statistics import median

from agv_system.phase11.field_plan import validate
from agv_system.phase11.lap_gates import Lap

# Korean label, required gate count, target rectangle. "home" requires a full lap.
STOPS = {
    "orange": ("주황", 2, (568, 22, 667, 102)),
    "green": ("녹색", 3, (264, 128, 378, 212)),
    "inner": ("녹색 좌측 분기", 4, (323, 250, 393, 308)),
    "purple": ("보라", 5, (190, 383, 331, 485)),
    "blue": ("파랑", 6, (352, 528, 485, 644)),
    "red": ("빨강", 7, (719, 534, 844, 646)),
    "outer": ("빨강 우측 분기", 8, (996, 379, 1055, 457)),
    "home": ("노랑 복귀", 9, (837, 205, 1035, 356)),
}
# Relative planning costs, not measured metres. Branch stops sit on the detours.
EDGES = {
    "start": (("orange", 1),), "orange": (("green", 1),),
    "green": (("purple", 3), ("inner", 2)), "inner": (("purple", 2),),
    "purple": (("blue", 1),), "blue": (("red", 1),),
    "red": (("home", 3), ("outer", 2)), "outer": (("home", 2),),
}
TURN = {"LEFT": "좌회전", "RIGHT": "우회전", "STRAIGHT": "직진"}


# Exit choices are expressed relative to the robot heading, not screen left/right.
CLOCKWISE = {
    "start": (("red",3),("outer",2)), "outer": (("red",2),),
    "red": (("blue",1),), "blue": (("purple",1),),
    "purple": (("green",3),("inner",2)), "inner": (("green",2),),
    "green": (("orange",1),), "orange": (("home",1),)
}


def plan(goal, green=None, red=None, blocked=(), direction="ccw"):
    if direction == "ccw":
        return _forward(goal,green,red,blocked)
    if direction != "cw" or goal not in STOPS:
        raise ValueError("direction or destination")
    manual = green is not None or red is not None
    if manual and (green not in ("RIGHT","STRAIGHT") or red not in ("LEFT","STRAIGHT")):
        raise ValueError("turn")
    forks = {"start":"outer" if red == "LEFT" else "red",
             "purple":"inner" if green == "RIGHT" else "green"}
    todo = [(0,("start",))]
    while todo:
        cost,path = heappop(todo)
        here = path[-1]
        if here == goal:
            explicit = manual or (bool(blocked) and list(path) != plan(goal,direction="cw")["path"])
            return dict(goal=goal, direction="cw", mode="manual" if explicit else "auto",
                        path=list(path),green="RIGHT" if "inner" in path else "STRAIGHT",
                        red="LEFT" if "outer" in path else "STRAIGHT")
        for to,weight in CLOCKWISE.get(here,()):
            if here+"-"+to not in blocked and (not manual or here not in forks or forks[here]==to):
                heappush(todo,(cost+weight,path+(to,)))
    raise ValueError("no clockwise path")


def _forward(goal, green=None, red=None, blocked=()):
    """Both overrides or neither. An override cannot invent a missing connection."""
    if goal not in STOPS:
        raise ValueError("destination")
    manual = green is not None or red is not None
    if manual:
        validate(dict(run="preview", green=green, red=red), "preview")
    forks = {"green": "inner" if green == "LEFT" else "purple",
             "red": "outer" if red == "RIGHT" else "home"}
    todo, seen = [(0, ("start",))], set()
    while todo:
        cost, path = heappop(todo)
        here = path[-1]
        if here in seen:
            continue
        seen.add(here)
        if here == goal:
            # Encode an alternate as explicit turns so the original AGV validator
            # can recompute it independently without accepting a PC-provided path.
            if blocked and not manual and list(path) != plan(goal)["path"]:
                manual = True
            return dict(goal=goal, mode="manual" if manual else "auto", path=list(path),
                        green="LEFT" if "inner" in path else "STRAIGHT",
                        red="RIGHT" if "outer" in path else "STRAIGHT")
        for to, weight in EDGES.get(here, ()):
            if here+"-"+to in blocked:
                continue
            if not manual or here not in forks or forks[here] == to:
                heappush(todo, (cost+weight, path+(to,)))
    raise ValueError("incompatible turn")


def checked(data):
    if type(data) is not dict:
        raise ValueError("plan")
    if data.get("mode")=="fastest":
        from .fastest import checked_fastest
        return checked_fastest(data)
    direction = data.get("direction","ccw")
    actual = plan(data.get("goal"), data.get("green"), data.get("red"), direction=direction) if (
        data.get("mode") == "manual") else plan(data.get("goal"),direction=direction)
    if actual != data:
        raise ValueError("route mismatch")
    return actual


def inside(goal, point):
    if not point:
        return False
    x, y, x2, y2 = STOPS[goal][2]
    return x <= point[0] <= x2 and y <= point[1] <= y2


class Trip:
    """Single-use arrival detector. Waiting for zero and rest is a separate state."""
    def __init__(self, spec):
        self.spec = checked(spec)
        self.goal = spec["goal"]
        self.lap = Lap()
        self.end = None
        self.hits = 0
        self.xs = {"green": [], "red": []}
        self.stopped = []

    @property
    def stage(self):
        return len(self.lap.history)

    def observe(self, now, point):
        if self.end:
            return self.end
        state = self.lap.observe(now, point)
        if state == "wait":
            self.hits = 0
            return state
        if state not in ("seen", "finish"):
            self.end = state
            return state
        x, y = point
        # Verify the corridor actually taken before accepting downstream stops.
        for key, step, lo, hi, straight, turn in (
                ("green", 4, 250, 305, 310, 323), ("red", 8, 390, 455, 982, 996)):
            samples = self.xs[key]
            if self.stage == step and lo <= y <= hi:
                samples.append(x)
            passed = self.stage > step or (self.stage == step and (
                y > hi if key == "green" else y < lo))
            if passed:
                expected = self.spec[key]
                if len(samples) < 3 or not (median(samples) <= straight if
                        expected == "STRAIGHT" else median(samples) >= turn):
                    self.end = "wrong_branch"
                    return self.end
        target = STOPS[self.goal][1]
        if self.stage > target:
            self.end = "missed"
        elif self.goal == "home":
            if state == "finish":
                self.end = "finish" if inside(self.goal, point) else "missed"
        else:
            self.hits = self.hits+1 if self.stage == target and inside(self.goal, point) else 0
            if self.hits >= 2:
                self.end = "finish"
            elif self.stage == target:
                x1, y1, x2, y2 = STOPS[self.goal][2]
                if (x < x1 if target == 2 else y > y2 if target <= 5
                        else x > x2 if target <= 7 else y < y1):
                    self.end = "missed"
        return self.end or "seen"

    def rest(self, stamp, point):
        if self.end != "finish" or not inside(self.goal, point):
            self.stopped.clear()
            return False
        if self.stopped and not 0 < stamp-self.stopped[-1][0] < .60:
            self.stopped.clear()
        self.stopped.append((stamp, point))
        self.stopped = self.stopped[-5:]
        return (len(self.stopped) >= 4 and stamp-self.stopped[0][0] >= .35
                and all(hypot(a[0]-b[0], a[1]-b[1]) <= 10
                        for _, a in self.stopped for _, b in self.stopped))
