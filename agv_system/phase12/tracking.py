"""Forward-camera steering diagnostics. No access to the motor or PC."""
from collections import deque
from math import isfinite
from statistics import median


class GreenCenter:
    """Correct a sustained outward error only on the selected outer line."""
    # Apparent bottom x when manually centred on this approach. Not intrinsics.
    reference = 119.5

    def __init__(self):
        self.history = deque(maxlen=4)
        self.last_green = None
        self.near = None

    def apply(self, pair, ts, route, choice, obs):
        if route.index == 2 and not route.join:
            self.last_green = ts
        source = obs.get("bottom_source")
        contact = obs.get("bottom_contact") or {}
        x = contact.get("x")
        branch = route.event and route.event[:3] == ("green", "STRAIGHT", 1)
        if (branch and not route.join and route.index in (2, 3)
                and route.event[4] >= 198 and self.last_green is not None
                and 0 <= ts-self.last_green < 1.75):
            self.near = ts
        exit_band = (self.near is not None and 0 <= ts-self.near < 1.10
                     and source == "single" and choice.get("curve_turn", 1.) < .22)
        local = (self.last_green is not None and route.index in (2, 3)
                 and (0 <= ts-self.last_green < 1.75 or exit_band))
        if not (local and route.commands["green"] == "STRAIGHT" and not route.fault
                and (source == "single" or (branch and source in ("distant_fork", "separate_fork")))
                and x is not None and isfinite(x) and not contact.get("clipped", True)
                and choice.get("action") == "bottom_center" and pair
                and 0 < pair[0] <= pair[1] <= 1. and choice.get("curve_turn", 0.) > -.12):
            self.history.clear()
            return pair
        error = self.reference-x
        if self.history and not 0 < ts-self.history[-1][0] < .12:
            self.history.clear()
        self.history.append((ts, error))
        if len(self.history) < 3 or min(e for _, e in self.history) <= 10.:
            return pair
        # Release as soon as the measured band closes. Never create a pivot,
        # reverse, speed change or new steering direction.
        remaining = min(error, median(e for _, e in self.history))
        closing = max(0., (self.history[0][1]-error)/(ts-self.history[0][0]))
        request = .34*min(1., (remaining-10.)/25.)*max(0., 1.-closing/92.)
        left, right = pair
        trim = min(max(0., left-.16*right), right*request)
        return (round(left-trim, 6), right) if trim > 0. else pair


def trial_options(route, cruise):
    trial = route.get("trial")
    if trial is None:
        return None
    if (trial not in ("balance", "purple", "baseline", "entry", "measure", "sample") or route["goal"] != "home"
            or any(route["plan"][key] != "STRAIGHT" for key in ("green", "red"))
            or (trial in ("balance", "measure", "sample") and cruise != .75)):
        raise ValueError("invalid field trial")
    return trial


class Balance:
    """One equal-output sample on a freshly confirmed straight, then R12."""
    def __init__(self, color="blue"):
        self.color = color
        self.first = None
        self.closed = False
        self.hits = 0
        self.errors = []

    def apply(self, pair, ts, error, color, single, allowed):
        if self.closed:
            return pair
        orange = self.color == "orange"
        good = (error is not None and abs(error) <= (34 if orange else 26) and color == self.color
                and single and allowed and 0 < min(pair) <= max(pair) <= .75
                and min(pair) >= .50*max(pair))
        if self.first is None:
            if color == self.color:
                self.hits += 1
            if self.hits > (62 if orange else 24):
                self.closed = True
            if orange:
                self.errors = (self.errors + [abs(error)])[-4:] if good else []
                if (self.hits < 20 or len(self.errors) < 4
                        or self.errors[-1] > self.errors[0]+1):
                    return pair
            if not good or self.closed:
                return pair
            self.first = ts
            self.initial = abs(error)
        if (not good or abs(error) > self.initial+7
                or not 0 <= ts-self.first < (.32 if orange else .48)):
            self.closed = True
            return pair
        return (max(pair),)*2

    def permitted(self, rejoin, choice):
        if self.color == "blue":
            return rejoin == "following"
        return (rejoin in ("following", "rejoining", "approaching_center")
                and abs(choice.get("curve_turn", 1.)) < .06)


def sample(index, choice, observation, pwm, applied):
    """Log measured and commanded values, including frames without bottom ink."""
    keys = ("bottom_error_px", "lateral_turn", "heading_turn", "curve_turn",
            "persistent_turn", "rejoin_turn_delta", "turn")
    values = tuple(round(float(choice[k]), 4) if choice.get(k) is not None else None for k in keys)
    contact = observation.get("bottom_contact") or {}
    return (index, observation.get("bottom_source"), contact.get("clipped"), *values, pwm, applied)
