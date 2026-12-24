"""Choose a measured arm before R12 bottom contact and its normal output guards."""
from collections import deque


def left_preview(pair, event):
    """Reduce only a forward inner track on an observed green left bend.

    Here the diverging strip can clip out at the left edge before it reaches
    y=198. Bottom-only steering would still trace the shared approach.
    """
    if not pair or not event or event[:3] != ("green", "LEFT", 0):
        return pair
    left, right = pair
    rows, y, x, competitor = event[3:7]
    if not (0 < left <= right <= .4 and rows >= 6 and y >= 111
            and x < 85 and competitor - x >= 24):
        return pair
    entry = min(1., (y - 101.) / 45.)
    bend = min(1., (85. - x) / 65.)
    return min(left, right * (1. - entry * bend)), right


class MatRoute:
    """Use once on a yellow-start course. No overhead input."""
    order = ("orange", "green", "blue", "red", "yellow")

    def __init__(self, context, features, plan, join=False, clockwise=False):
        if __package__:
            from .field_plan import SIDES, CW_SIDES
        else:
            from field_plan import SIDES, CW_SIDES
        self.clockwise = clockwise
        table = CW_SIDES if clockwise else SIDES
        self.sides = {k: choices[plan[k]] for k, choices in table.items()}
        if clockwise:
            self.order = ("red","blue","green","orange","yellow")
        self.commands = dict(plan)
        self.context = context
        self.original = context.observe
        self.features = features
        self.index = 0
        self.join = join
        if join:
            self.index = self.order.index("blue")
        self.used = set()
        self.close_pair = deque(maxlen=3)
        self.last = self.started = None
        self.samples = deque(maxlen=2)
        self.event = None
        self.fault = None
        self.past = set()

    def depart(self, index, past):
        self.index = index
        self.past = set(past)
        self.used.clear()
        self.samples.clear()
        self.close_pair.clear()
        self.started = self.last = None

    def _select(self, key, now, path, rows):
        ctx = self.context
        side = self.sides[key]
        chosen, group = self.features.branch_path(path, rows, side, ctx.trace_bottom)
        if not group:
            return path
        ctx.alternatives = group
        ctx.split_side = side
        ctx.fork_route = key + "_" + self.commands[key]
        # Discard the default arm history for this entry. Do not seed a later
        # yellow crossing from the competing left band on a right turn.
        ctx.branches.clear()
        y, l, r = min(group, key=lambda row: abs(row[0]-156))
        ctx.branches.append((now, y, (l, r)[side], l, r, ctx.fork_route))
        if key == "red" and ctx.crossing is not None:
            ctx.crossing.remember(group, now)
        self.event = (key, self.commands[key], side, len(group), *group[0], *group[-1])
        self.last = now
        # At the clockwise yellow start the diverging arm can already
        # leave the field of view at row 156. Require a stable near pair.
        y0,l0,r0 = group[0]
        self.close_pair.append((key,now,y0,(l0,r0)[side]))
        if group[0][0] >= 198 or (self.clockwise and key == "red" and len(self.close_pair)==3
                and all(k==key and 0<=now-t<.18 and y>=150 and abs(x-(l0,r0)[side])<24
                        for k,t,y,x in self.close_pair)):
            self.used.add(key)
        return chosen

    def observe(self, bgr, mask, path, now, stripe, frame_marker=None):
        self.event = None
        ctx = self.context
        default = self.original(bgr, mask, path, now, stripe, frame_marker)
        if self.fault or not default:
            return []
        if not stripe:
            return default
        mark = ctx.landmark
        if self.index==5 and (mark==self.order[0] or (self.clockwise and mark!="yellow")):
            self.depart(0,())
        if self.index < len(self.order) and mark == self.order[self.index]:
            self.index += 1
        if self.clockwise:
            # A clockwise fork precedes the red/green pad. Only use pairs
            # actually visible on departure from yellow and after blue.
            # A distant pad can already be in view before the entry reaches the tracks.
            key = "red" if self.index <= 1 else "green" if self.index <= 3 else None
            if key is None:
                self.samples.clear()
                self.started = self.last = None
                return default
        elif self.index < 2 or (self.join and self.index < 4):
            return default
        else:
            key = "green" if self.index < 4 else "red"
        if (not self.clockwise and not self.join and self.index >= 4
                and "green" not in self.used and "green" not in self.past):
            self.fault = "missed_green"
            return []
        if not self.clockwise and self.index == 5 and "red" not in self.used:
            self.fault = "missed_red"
            return []
        if self.started is not None and (now-self.last > .32 or now-self.started > 6.):
            self.started = None
            self.samples.clear()
        if key in self.past or (self.started is None and key in self.used):
            return default
        if not self.clockwise and ctx.direction == "yellow_through":
            return default
        group = self.features.connected_pair(self.features.fork_rows(bgr, mask, path))
        if len(group) < 5 or group[0][0] - group[-1][0] < 20:
            self.samples.clear()
            return default
        if self.started is None:
            if group[0][0] < 101:
                self.samples.clear()
                return default
            self.samples.append((now, group[0]))
            if len(self.samples) < 2:
                return default
            t, prior = self.samples[0]
            if not (0 < now-t < .15 and max(abs(a-b) for a,b in zip(prior, group[0])) <= 35):
                return default
            self.started = now
        return self._select(key, now, path, group)


def attach_route(policy, plan, join=False, clockwise=False):
    # R12 has already loaded its own mat_context alongside mat_drive.
    import mat_context
    ctx = policy._ctl.context
    route = MatRoute(ctx, mat_context, plan, join, clockwise)
    ctx.observe = route.observe
    ctl = policy._ctl
    original = ctl.steer_from_bottom

    def steer(*args, **kwargs):
        pair, label = original(*args, **kwargs)
        # The preview thresholds use the original 0.40 scale.
        scale = max(pair)/.40 if pair and max(pair) > .40 else 1.
        normal = tuple(v/scale for v in pair) if scale > 1 else pair
        preview = left_preview(normal, route.event)
        adjusted = (preview[0]*scale, pair[1]) if preview != normal else pair
        if adjusted != pair:
            ctl.target = list(adjusted)
            ctl.choice["left_preview"] = (pair, adjusted)
        return adjusted, label

    ctl.steer_from_bottom = steer
    return route
