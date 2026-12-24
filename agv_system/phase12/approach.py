"""On-board, forward-facing camera approach controller for the CCW print.

Distances below are integrals of mean track commands, in PWM seconds. These
are empirical short-range estimates, not physical distance or wheel feedback.
"""
from math import isfinite

if __package__:
    from ..phase11.lap_window import inner_reverse_limit, valid_cruise
    from .fastest import PADS, fastest, pad_order
else:
    from lap_window import inner_reverse_limit, valid_cruise
    from fastest import PADS, fastest, pad_order


ORDER = ("orange", "green", "blue", "red", "yellow")
# R12 calls both purple and blue 'blue'. Purple and the two unpainted
# turn stops use the preceding colour plus confirmed branch selection.
ANCHOR = dict(orange="orange", green="green", inner="green", purple="green",
              blue="blue", red="red", outer="red", home="yellow")
OFFSET = dict(orange=.53, green=.78, inner=1.54, purple=2.87,
              blue=.56, red=.44, outer=2.57, home=.60)
# Expected mark width and maximum distance to its far edge, including gaps.
WIDTH = (1.95, 2.23, 3.94, 2.10, 1.80)
BUDGET = (5.4, 4.7, 5.9, 3.8, 5.4)


class FrontTrip:
    """Consume only front camera events, monotonic capture time and applied PWM."""
    def __init__(self, goal, cruise, join=False, entry=False, clockwise=False,
                 departure="home", wrap=False):
        if (goal not in ANCHOR or not valid_cruise(cruise) or (entry and join)
                or ((join or entry) and goal != "home")):
            raise ValueError("destination or cruise")
        if clockwise and (join or entry):
            raise ValueError("clockwise requires yellow start")
        self.clockwise = clockwise
        self.order = ("red","blue","green","orange","yellow") if clockwise else ORDER
        self.width = (2.10,3.94,2.23,1.95,1.80) if clockwise else WIDTH
        self.budget = (5.4,4.7,5.9,4.7,5.4) if clockwise else BUDGET
        self.goal, self.cruise = goal, cruise
        self.index = self.count = self.gap = 0
        # Supervised start on the straight after green. Require real blue,
        # red and yellow observations, never manufacture a green arm.
        self.join = join
        self.entry = entry
        if join:
            self.index = ORDER.index("blue")
        self.start = self.last = self.tick = None
        self.s = self.origin = self.forward = 0.
        self.exits, self.forks = {}, set()
        self.end = self.remaining = None
        self.limit = cruise
        self.braking = False
        self.wrap = wrap
        self.departure = departure
        self.pads = pad_order("cw" if clockwise else "ccw")
        self.past = set()
        if departure!="home":
            if departure not in PADS or join or entry:
                raise ValueError("origin")
            # The blue marker spans two pads. Start halfway through it only
            # when departing the first of the two in this direction.
            stages = (1,1,2,3,4) if clockwise else (1,2,2,3,4)
            self.index = stages[self.pads.index(departure)]
            if clockwise:
                self.past.add("red")
                if departure in ("green","orange"):
                    self.past.add("green")
            elif departure in ("purple","blue","red"):
                self.past.add("green")
            if not clockwise and departure=="green":
                self.exits["green"] = -OFFSET["green"]

    def next_pad(self):
        """First centre with braking margin, in the current lap only."""
        for pad in self.pads:
            if self.departure!="home" and self.pads.index(pad)<=self.pads.index(self.departure):
                continue
            if self.clockwise and pad=="blue":
                if self.index>1 or (self.index==1 and self.start is not None
                                    and self.s-self.start>1.11):
                    continue
            anchor = ({"purple":"blue","home":"yellow"}.get(pad,pad)
                      if self.clockwise else ANCHOR[pad])
            if anchor in self.exits:
                if not self.clockwise and pad=="purple" and self.s-self.exits[anchor]<=OFFSET[pad]-1.05:
                    return pad
                continue
            if self.start is not None and self.order[self.index]==anchor and pad!="purple":
                if self.width[self.index]+OFFSET[pad]-(self.s-self.start)<1.05:
                    continue
            return pad

    def redirect(self, goal, ceiling):
        if goal not in PADS or self.braking or self.end or self.entry or self.join:
            return None
        first = self.next_pad()
        if not first:
            return None
        if goal==first:
            self.goal,self.wrap = goal,False
            return "direct",first
        route = fastest(goal,"cw" if self.clockwise else "ccw",self.cruise,
                        origin=first,rolling=True,ceiling=ceiling)
        if route["pivot"]:
            self.goal,self.wrap = first,False
            return "pivot",first
        self.goal = goal
        self.wrap = self.pads.index(first)>self.pads.index(goal)
        return ("lap" if self.wrap else "direct"),first

    def applied(self, pair):
        self.forward = max(0., sum(pair)/2.)

    def observe(self, stamp, color, arm):
        if self.end:
            return self.end
        if not isfinite(stamp) or (self.tick is not None and not 0 < stamp-self.tick <= .20):
            self.end = "stale"
            return self.end
        if self.tick is not None:
            self.s += (stamp-self.tick)*self.forward
        self.tick = stamp
        if self.entry:
            if color == "yellow":
                self.count += 1
                self.gap = 0
            elif self.count >= 4:
                self.gap += 1
                if self.gap >= 4:
                    self.entry = False
                    self.count = self.gap = 0
                    self.origin = self.s
            else:
                self.end = "missing_entry"
            if self.s > 2.6:
                self.end = "missed_gate"
            return self.end or "seen"
        if arm in ("green", "red"):
            self.forks.add(arm)
        if self.index < len(self.order):
            expected = self.order[self.index]
            if color == expected:
                if self.count == 0:
                    self.start = self.s
                self.last, self.gap = self.s, 0
                self.count += 1
            elif self.count < 4:
                self.start = self.last = None
                self.count = 0
            else:
                self.gap += 1
                if self.gap >= 4:
                    width = .52*self.width[self.index]
                    if self.join and expected == "blue":
                        width = .65  # only the remaining portion is visible
                    if expected=="blue" and self.departure==("blue" if self.clockwise else "purple"):
                        width = .65
                    if self.last-self.start >= width:
                        self.exits[expected] = self.last
                        self.index += 1
                        self.origin = self.last
                    self.start = self.last = None
                    self.count = self.gap = 0
            if self.index < len(self.order) and self.s-self.origin > self.budget[self.index]:
                self.end = "missed_gate"
                return self.end
        required = (("red","red"),("green","green")) if self.clockwise else (
            ("blue","green"),("yellow","red"))
        if any(gate in self.exits and key not in self.past and key not in self.forks
               and not (self.join and key=="green") for gate,key in required):
            self.end = "wrong_branch"
            return self.end
        if self.wrap:
            if "yellow" in self.exits:
                self.wrap = False
                self.departure = "home"
                self.index = 0
                self.exits.clear()
                self.past.clear()
                self.forks.clear()
            return "seen"
        if self.clockwise:
            return self.reverse_approach(arm)

        anchor = ANCHOR[self.goal]
        if anchor in self.exits:
            self.remaining = OFFSET[self.goal]-(self.s-self.exits[anchor])
        elif self.start is not None and self.order[self.index] == anchor:
            self.remaining = max(OFFSET[self.goal],
                                 self.width[self.index]+OFFSET[self.goal]-(self.s-self.start))
        else:
            self.remaining = None
        return self.ramp()

    def reverse_approach(self, arm):
        # The two diverging arms come BEFORE their pads in this direction.
        # Use a continuous near-field fork for the unpainted branch stops.
        if arm in ("red","green"):
            self.exits.setdefault("arm_"+arm, self.s)
        anchor = dict(inner="arm_green",outer="arm_red",purple="blue",
                      home="yellow").get(self.goal,self.goal)
        if anchor in ("arm_green","arm_red"):
            if anchor in self.exits:
                self.remaining = .53-(self.s-self.exits[anchor])
        elif self.goal == "blue":
            # Blue and purple merge in the R12 label. Blue is the first pad here.
            if self.index == 1 and self.start is not None and self.count >= 4:
                self.remaining = 2.16-(self.s-self.start)
            elif self.index == 1 and self.braking and self.start is None:
                self.end = "missed"
                return self.end
            elif self.index >= 2:
                self.end = "missed"
                return self.end
        elif anchor in self.exits:
            offset = .65 if self.goal=="purple" else OFFSET[self.goal]
            self.remaining = offset-(self.s-self.exits[anchor])
        elif self.start is not None and self.order[self.index] == anchor:
            self.remaining = self.width[self.index]+.50-(self.s-self.start)
            self.remaining = max(.50,self.remaining)
        else:
            self.remaining = None
        return self.ramp()

    def ramp(self):
        if self.remaining is not None and self.remaining <= 1.05:
            self.braking = True
        if self.braking:
            if self.remaining is not None:
                ramp = min(1., max(0., (self.remaining-.14)/.86))
                self.limit = min(self.limit, round(.28+(self.cruise-.28)*ramp, 4))
                if self.remaining <= 0:
                    if ((self.goal in (("inner",) if self.clockwise else ("inner", "purple")) and "green" not in self.forks)
                            or (self.goal == "outer" and "red" not in self.forks)):
                        self.end = "wrong_branch"
                    else:
                        self.end = "finish"
        return self.end or "seen"


class Output:
    """R12 chooses the differential. Only the destination limits both tracks."""
    def __init__(self, cruise):
        if not valid_cruise(cruise):
            raise ValueError("cruise")
        self.cruise = cruise

    def apply(self, left, right, cap):
        high, low = max(left, right), min(left, right)
        if not (all(isfinite(n) for n in (left, right, cap))
                and 0 < high <= self.cruise and low >= -inner_reverse_limit(high)
                and .28 <= cap <= self.cruise):
            raise ValueError("unsafe input")
        if high <= cap:
            return left, right
        factor = cap/high
        floor = -inner_reverse_limit(cap)
        return tuple(max(floor, round(a*factor, 6)) for a in (left, right))
