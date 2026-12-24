"""Direction-free original-mat controller. Every motor decision uses fresh camera evidence."""
import math
from collections import deque
import time
import cv2
import numpy as np
from auto_track import MAX_AGE, image_stripe, trace_stripe
from image_follow import visible_path
from mat_context import MatContext, boundary_only, connected_pair, fork_rows, marker


def clip(x, low, high):
    return max(low, min(high, x))


def row_x(path, row):
    for (x1,y1),(x2,y2) in zip(path,path[1:]):
        if y1 >= row >= y2 and y1 > y2:
            return x1 + (x2-x1)*(y1-row)/(y1-y2)
    return None


def bottom_contact(bgr, path):
    """Follow the selected stripe to row 223 using only pixels in this frame."""
    start_y = min(216, int(path[0][1]))
    if start_y < 198:
        return None
    anchor = row_x(path, start_y)
    if anchor is None:
        return None
    x = int(clip(round(anchor), 0, 223))
    # Purple and black can have equal grayscale intensity. A local BGR reference
    # also identifies the same tape across the last few rows of that marking.
    ref = np.median(bgr[start_y-1:start_y+2, max(0,x-1):x+2].reshape(-1,3), axis=0)
    roi = bgr[start_y:224]
    lo = np.maximum(0, ref - 26).astype(np.uint8)
    hi = np.minimum(255, ref + 26).astype(np.uint8)
    match = cv2.inRange(roi, lo, hi)
    blue, green, red = cv2.split(roi.astype(np.int16))
    match[(np.abs((blue-green) - (ref[0]-ref[1])) > 21)
          | (np.abs((red-green) - (ref[2]-ref[1])) > 21)] = 0
    # Require one continuous band all the way down. A neighbouring stripe or
    # paint below a missing row cannot supply a substitute bottom measurement.
    edges = np.diff(np.pad((match != 0).astype(np.int8), ((0,0),(1,1))), axis=1)
    yr, starts = np.nonzero(edges == 1)
    _, ends = np.nonzero(edges == -1)
    if not len(starts):
        return None
    bounds = np.searchsorted(yr, np.arange(len(edges)+1))
    left = right = x
    for i in range(len(edges)):
        best = None
        for j in range(bounds[i], bounds[i+1]):
            l, r = int(starts[j]), int(ends[j])-1
            if 2 <= r-l+1 <= 78 and l <= right and left <= r:
                center = .5*(l+r)
                gap = abs(center - .5*(left+right))
                if i == 0 or gap <= 9.:
                    if best is not None:  # A split below the sampled path is ambiguous.
                        return None
                    best = (gap, l, r)
        if best is None:
            return None
        _, left, right = best
    return (left, right)


def stripe_bend(path, near_y, end_y):
    """Signed change of tangent along the current connected stripe, positive left."""
    if near_y-end_y < 85:
        return 0.
    rows = [max(end_y, near_y-d) for d in (0,35,70,105,140,170)]
    xs = [row_x(path, y) for y in rows]
    slopes = [(x0-x1)/max(24., y0-y1) for x0,x1,y0,y1 in zip(xs,xs[1:],rows,rows[1:])]
    near = .65*slopes[0] + .35*slopes[1]
    ahead = slopes[2]
    if rows[3]-rows[4] >= 18:
        ahead = .35*ahead + .65*slopes[3]
    if rows[4]-rows[5] >= 18:
        ahead = .70*ahead + .30*slopes[4]
    bend = ahead-near
    if bend*ahead <= 0.:
        return 0.
    return math.copysign(min(abs(ahead),abs(bend)), ahead)


def same_strip(current, previous, tolerance=36.):
    if not previous or not current:
        return False
    offsets=[]
    for x,y in current:
        last=row_x(previous,y)
        if last is not None:
            offsets.append(abs(x-last))
    count = len(offsets)
    if count < 3:
        return False
    offsets.sort()
    middle = count // 2
    median = offsets[middle] if count % 2 else .5 * (offsets[middle-1] + offsets[middle])
    return median <= tolerance


def reflected_tape(bgr, mask, previous, threshold, pigment, strength):
    # Accept a lit tape section only while it continues freshly confirmed outer ink.
    if len(previous)<4:
        return []
    path=trace_stripe(bgr,mask,previous,threshold,strength)
    if len(path)<4 or not same_strip(path,previous,17.):
        return []
    pts=np.asarray(path,dtype=float)
    x,y=np.rint(pts).astype(int).T
    if float(np.median(mask[1,y//4,x//4]))<.75:
        return []
    b,g,r=bgr[y,x].astype(float).T
    if pigment:
        feat=np.column_stack(((b-g)/(g+16),(r-g)/(g+16),(b-r)/(r+16)))
        if np.mean(((feat @ np.asarray(pigment["weights"])+pigment["bias"])>pigment["cutoff"]) & (b-g>8))>=.70:
            return []
    inside=(x>=14)&(x<=209)
    if inside.sum()<3:
        return []
    x,y=x[inside],y[inside]
    gray=cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY).astype(np.int16)
    # A seam has only one flank; require two brighter flanks on several current rows.
    center=gray[y,x]
    flank=np.maximum.reduce([np.minimum(gray[y,x-d],gray[y,x+d])-center for d in (6,10,14)])
    return path if np.count_nonzero(flank>=10)>=max(3,int(.4*len(x))) else []


def descriptor(path,turn):
    x,y=path[0]
    m,my=min(path,key=lambda p:abs(p[1]-(y-50)))
    f,fy=min(path,key=lambda p:abs(p[1]-(y-105)))
    e=(112.-x)/112.
    sign=1. if e>=0 else -1.
    return [2*abs(e),clip((x-m)/max(12.,y-my)*sign,-1.5,1.5),
            clip((m-f)/max(20.,my-fy)*sign,-1.5,1.5),2*turn*sign,min(y-fy,105)/105.]


def inner_reverse_limit(forward):
    """Bound a signed command in the six-decimal units sent to the motor worker."""
    return round(min(.18, .45 * max(0., round(forward, 6))), 6)


def limit_drive_speed(left, right, speed):
    """A slider change between inference and dispatch scales the reverse allowance too."""
    if not (0. < speed <= 1. and math.isfinite(left) and math.isfinite(right)):
        return 0., 0.
    forward = min(speed, max(left, right))
    floor = -inner_reverse_limit(forward)
    return max(floor, min(left, speed)), max(floor, min(right, speed))


class BottomHistory:
    """Three or more distinct measurements of the same bottom contact."""
    def __init__(self):
        self.samples = deque(maxlen=32)
        self.route = None

    def observe(self, route, captured, error):
        samples = self.samples
        if (not route or route != self.route or (samples and
                (not 0. < captured - samples[-1][0] < .12 or abs(error - samples[-1][1]) > 16.))):
            samples.clear()
        self.route = route
        if route:
            samples.append((captured, error))
            # Keep the sample straddling the 120 ms look-back at this camera rate.
            while len(samples) > 1 and captured - samples[1][0] >= .12:
                samples.popleft()
        return len(samples)

    def center_turn(self, gain):
        if not gain or len(self.samples) < 3:
            return 0.
        now, error = self.samples[-1]
        duration = now - self.samples[0][0]
        if duration < .12 or abs(error) < 20.:
            return 0.
        sign = math.copysign(1., error)
        offsets = [value * sign for _, value in self.samples]
        if min(offsets) <= 0.:
            return 0.
        rate = (offsets[-1] - offsets[0]) / duration
        closing = max(offsets) - offsets[-1]
        release = clip(1. - closing / 3., 0., 1.) * clip(1. + rate / 30., 0., 1.)
        # Position and outward movement buy turn early. A measured return
        # unloads this term even if the absolute offset is still large.
        demand = .20 + .80 * clip((abs(error) - 20. + clip(.10*rate, 0., 12.)) / 38., 0., 1.)
        return sign * gain * demand * release


class MainlineRejoin:
    """Keep steering toward a measured stripe until it is within the release band."""
    def __init__(self, gain):
        self.gain = gain
        self.history = BottomHistory()
        self.side = 0
        self.trim = 0.

    def steer(self, route, captured, error, dt, age, tangent, bend, ordinary, corner):
        count = self.history.observe(route, captured, error)
        if count < 2:
            self.side, self.trim = 0, 0.
        samples = self.history.samples
        magnitude = abs(error)
        side = 1 if error > 0. else -1
        if self.side != side or magnitude <= 12.:
            self.side, self.trim = 0, 0.
        if count < 3 or captured - samples[0][0] < .10:
            return ordinary, "acquiring" if route else "no_verified_bottom", None
        if not self.side:
            if min(side * value for _, value in samples) < 20.:
                return ordinary, "following", None
            self.side = side
        # The upper stripe supplies heading. Only actual movement of its bottom
        # can tell us that the lateral error is closing in time to release.
        closing = side * (samples[0][1] - error) / (captured - samples[0][0])
        remaining = magnitude - max(0., closing) * clip(age + dt, .06, .20)
        taper = clip((magnitude - 12.) / 22., 0., 1.)
        self.trim = min(.25, self.trim + .38 * dt * clip((remaining - 14.) / 28., 0., 1.))
        heading = clip(.32 * tangent + .24 * bend, -.20, .20)
        floor = self.gain * clip((magnitude - 12.) / 58., 0., 1.) + taper * (self.trim + side * heading)
        toward = max(side * ordinary, min(1., floor))
        # Unload only inward recovery when measured motion predicts a crossing;
        # leave same-stripe curvature available for the upcoming turn.
        closing_weight = clip((closing - 16.) / 14., 0., 1.)
        approach = clip((35. - remaining) / 14., 0., 1.) * closing_weight
        toward -= approach * max(0., toward - side * ordinary)
        release = clip((21. - remaining) / 14., 0., 1.) * closing_weight
        if release > 0.:
            preview = max(0., side * corner)
            keep = min(side * ordinary, preview)
            toward += release * (keep - toward)
        return side * toward, "approaching_center" if release > 0. else "rejoining", remaining


def rejoin_contact_key(context, state, route, span, path, strength):
    if route:
        return route
    # A fork in the distance leaves a common foreground stem. Accept it only
    # with a selected rectangle arm, optical support, and clear bottom edges.
    if state == "yellow_crossing":
        key = "locked_rectangle"
    elif (state == "distant_fork" and context.fork_route and context.split_side is not None
          and context.alternatives and context.alternatives[0][0] <= 176):
        key = ("stem", context.fork_route, context.split_side)
    else:
        return None
    if (span is None or not 0 < span[0] < span[1] < 223 or not 4 <= span[1] - span[0] <= 42
            or path[0][1] < 206 or path[-1][1] > 186 or strength is None):
        return None
    previous = .5 * sum(span)
    previous_y = 223
    for y in (216, 206, 196, 186):
        x = row_x(path, y)
        if x is None or abs(x - previous) > 1.4 * (previous_y - y) + 2.:
            return None
        if strength[y, int(round(x))] < 10:
            return None
        previous, previous_y = x, y
    return key


class CornerReverse:
    """Allow one short inner-track pulse per sustained, measured corner demand."""
    def __init__(self, entry_fraction=0., release_px=1.5):
        self.entry_fraction = entry_fraction
        self.release_px = release_px
        self.reset()

    def reset(self):
        self.side = 0
        self.since = self.pulse_at = None
        self.peak_error = 0.
        self.spent = False

    def inner_pwm(self, captured, turn, error, outer, inner, confirmed):
        magnitude = abs(error)
        side = 1 if turn > 0. else -1
        if not confirmed or turn * error <= 0. or magnitude < 64. or abs(turn) < .86:
            self.reset()
            return inner, "idle"
        if self.side != side:
            self.reset()
            self.side = side
        if self.spent:
            return inner, "released"
        if abs(turn) < .94 or magnitude < 72.:
            self.spent = self.pulse_at is not None
            self.since = None
            return inner, "idle"
        if self.since is None:
            self.since = captured
            self.peak_error = magnitude
        self.peak_error = max(self.peak_error, magnitude)
        if self.peak_error - magnitude >= self.release_px:
            self.spent = True
            return inner, "returning"
        if captured - self.since < .12:
            return inner, "confirming"
        if self.pulse_at is None:
            if round(inner, 6) > round(self.entry_fraction * outer, 6):
                return inner, "confirming"
            # Issue a fresh neutral command before allowing signed output.
            self.pulse_at = captured
            return 0., "neutral"
        elapsed = captured - self.pulse_at
        if elapsed >= .30:
            self.spent = True
            return inner, "released"
        strength = min(1., elapsed/.12, (.30-elapsed)/.09)
        return -strength * inner_reverse_limit(outer), "reverse"


class MatDrive:
    def __init__(self, profile):
        self.profile=profile
        self.context=MatContext(profile)
        self.trace_bottom = bool(profile.get("verified_fork_bottom"))
        self.fork_reverse = bool(profile.get("confirmed_fork_reverse"))
        self.center_gain = float(profile.get("center_return_gain", 0.))
        self.corner_reverse = None
        if profile.get("inner_reverse_assist"):
            # Measured band midpoints have half-pixel resolution.
            self.corner_reverse = CornerReverse(.02, .5) if self.fork_reverse else CornerReverse()
        self.context_ms=0.
        self.common_gain=float(profile.get("common_gain", .50))
        self.ink_worker=None
        e=profile.get("recovery_envelope")
        self.bank=np.asarray(e["centers"],dtype=np.float32) if e else None
        self.radius=float(e["radius"]) if e else 0.
        self.last_capture=None
        self.frame_turn=self.frame_mask=None
        self.trace_ms=0.
        self.stop("startup")

    def start_ink(self,bgr,context=False):
        from concurrent.futures import ThreadPoolExecutor
        if self.ink_worker is None:
            self.ink_worker=ThreadPoolExecutor(max_workers=1)
        def compute():
            tick=time.monotonic()
            strength=image_stripe(bgr)
            ink_ms=1000*(time.monotonic()-tick)
            if not context:return strength,ink_ms
            mark_start=time.perf_counter()
            value=marker(bgr)
            return strength,ink_ms,(value,1000*(time.perf_counter()-mark_start))
        return self.ink_worker.submit(compute)

    def close(self):
        if self.ink_worker is not None:
            self.ink_worker.shutdown(wait=True)
            self.ink_worker=None

    def stop(self, reason):
        self.context.reset()
        self.cause,self.count,self.path=reason,0,[]
        self.target=self.choice=self.control_time=self.edge_sample=None
        self.raw_path=[]
        self.recapture=self.drift_rate=self.unusual_until=0.
        self.bend=None
        self.offset_since = None
        self.bottom_sample = None
        self.center_window = deque(maxlen=16)
        self.bottom_history = BottomHistory()
        gain = self.profile.get("mainline_rejoin_gain", 0.)
        self.rejoin = MainlineRejoin(gain) if gain else None
        self.last_fork_time = -float("inf")
        if self.corner_reverse is not None:
            self.corner_reverse.reset()
        self.preview_entry = None
        self.field_entry = None
        self.observation={"path":[],"reason":reason}

    def bend_preview(self, path, continuous, captured):
        """Look for curvature beyond the local stripe heading before the near point turns."""
        if continuous:
            near = row_x(path, 186.)
            middle = row_x(path, 146.)
            ahead = row_x(path, 86.)
            tip = row_x(path, 56.)
            if None not in (near, middle, ahead, tip) and abs(near - middle) <= 20.:
                heading = middle - near
                bend = middle + 2.25 * heading - tip
                side = 1. if bend > 0. else -1.
                if (abs(bend) >= 22. and side * (middle + 1.5 * heading - ahead) >= 7.
                        and side * (112. - tip) >= 12.
                        and side * (ahead - tip) >= 4. and side * (middle - tip) >= 8.):
                    reach = side * (middle - tip)
                    if self.preview_entry is None or self.preview_entry[0] != side:
                        self.preview_entry = (side, captured, reach)
                    _, started, initial = self.preview_entry
                    if captured - started >= .12 and reach >= initial + 4.:
                        return side * clip(.16 + .003 * (abs(bend) - 22.), .16, .30)
                    return 0.
        self.preview_entry = None
        return 0.

    def offset_trim(self, path, stripe_continues, tangent, captured):
        """Reduce the inner track only for a sustained, roughly parallel lateral offset."""
        if stripe_continues:
            near = row_x(path, 206.)
            middle = row_x(path, 166.)
            far = row_x(path, 126.)
            if near is not None and middle is not None and far is not None:
                side = 1. if near < 112. else -1.
                near_error = side * (112. - near)
                middle_error = side * (112. - middle)
                if (near_error > 45. and middle_error > 38. and side * tangent > .10
                        and abs(near - middle) <= 12. and abs(middle - far) <= 15.):
                    if self.offset_since is None or self.offset_since[0] != side:
                        self.offset_since = (side, captured)
                    duration = captured - self.offset_since[1]
                    strength = (clip((duration - .58) / .28, 0., 1.)
                                * clip((near_error - 45.) / 44., 0., 1.)
                                * clip((middle_error - 38.) / 32., 0., 1.))
                    return side * .62 * strength
        self.offset_since = None
        return 0.

    def preview_geometry(self, path, support, turn, dt, previous_path, strength):
        """Steer along the visible selected band, looking past the near camera rows."""
        tip = support in ("edge_tip", "corner_tip")
        # Stop at a discontinuity between branches. A geometrically unrelated far
        # sample would give a powerful but spurious turn at a crossing.
        end = path[0][1]
        for (x0, y0), (x1, y1) in zip(path, path[1:]):
            if y0 <= y1:
                break
            if abs(x1 - x0) > 3.2 * (y0 - y1) + 3.:
                # A near-horizontal bend can traverse many columns between
                # scanlines. Distinguish real connecting ink from a white gap.
                hits = 0
                for sample in range(1, 8):
                    xx = int(round(x0 + (x1-x0)*sample/8.))
                    yy = int(round(y0 + (y1-y0)*sample/8.))
                    if strength[max(0, yy-2):yy+3, xx].max() >= 12:
                        hits += 1
                if hits < 6:
                    break
            end = y1
        near_y = max(end, min(206., path[0][1]))
        near = row_x(path, near_y) if near_y != path[0][1] else path[0][0]
        middle_y = max(end, near_y - 60.)
        ahead_y = max(end, near_y - 140.)
        middle = near if middle_y == near_y else row_x(path, middle_y)
        ahead = middle if ahead_y == middle_y else row_x(path, ahead_y)
        edge = (112. - near) / 112.
        heading = clip((near - middle) / max(30., near_y - middle_y), -1.5, 1.5)
        exit_heading = clip((middle - ahead) / max(35., middle_y - ahead_y), -1.5, 1.5)
        # Measure motion at the same image row. A tip on a different row is
        # never substituted for a measurement of lateral motion.
        last_near = row_x(previous_path, near_y) if previous_path and .0001 < dt < MAX_AGE else None
        velocity = clip((last_near - near) / (112. * dt), -1.5, 1.5) if last_near is not None else 0.
        lateral = .42 * edge
        heading_turn = .48 * heading + .50 * exit_heading
        # A distant bend can enter the top of the image while the foreground
        # still points back towards centre. Extend the preview only across a
        # second, contiguous span that bends further in the same direction.
        tip_y = max(end, near_y - 170.)
        tail = row_x(path, tip_y) if ahead_y - tip_y >= 18. else None
        if tail is not None and abs(ahead - tail) >= 7.:
            tip_heading = clip((ahead - tail) / (ahead_y - tip_y), -1.5, 1.5)
            if exit_heading * tip_heading >= 0. and abs(tip_heading) > abs(exit_heading):
                heading_turn += clip(.20 * (tip_heading - exit_heading), -.18, .18)
        steering = lateral + heading_turn + .055 * velocity
        if (abs(edge) < .16 and near_y - ahead_y >= 100. and abs(near - middle) <= 7.
                and abs(middle - ahead) <= 8. and (tail is None or abs(ahead - tail) < 7.)):
            steering = .55 * lateral + .35 * heading_turn + .018 * velocity
        span = near_y - ahead_y
        if tip:
            steering = math.copysign(.92, edge)
        elif span < 30.:
            # The present band is too short to measure both tangents. Retain
            # the on-frame model cue only when it agrees with the visible ink.
            if turn * edge > 0.:
                steering += .25 * turn * (1. - span / 30.)
        return steering, lateral, heading_turn, velocity, [near_y, middle_y, ahead_y], [near, middle, ahead], end > path[-1][1]

    def field_steering(self, chosen_path, previous_chosen, continuing, kind, turn, dt, captured, speed, high, steering, strength):
        """Advance a changing corner, then taper the correction as the near band returns."""
        initial = steering
        tip = kind in ("edge_tip", "corner_tip")
        same_branch = continuing and same_strip(chosen_path, previous_chosen)
        preview, lateral, heading, velocity, rows, measured_x, disconnected = self.preview_geometry(
            chosen_path, kind, turn, dt, previous_chosen if same_branch else [], strength)
        near, middle, ahead = measured_x
        edge_now = (112. - near) / 112.
        side = math.copysign(1., heading)
        foreground = (near - middle) / max(30., rows[0] - rows[1])
        bend = side * (heading - foreground)
        # Latch only the approach. A long corner must not retrigger its own
        # preview until the measured exit straightens or changes direction.
        curve = (not tip and rows[0] - rows[2] >= 55. and abs(heading) > .10
                 and bend > .105 and side * (112. - ahead) > -16.)
        if not same_branch:
            self.field_entry = None
        # Trigger on an opening exit across successive captures. A steady
        # bend that merely remains in view does not start a new correction.
        motion_row = max(rows[2], 56.)
        current_x = row_x(chosen_path, motion_row)
        prior_x = row_x(previous_chosen, motion_row) if same_branch else None
        opening = (current_x is not None and prior_x is not None and dt > 0.
                   and side * (prior_x - current_x) > max(.65, 14. * dt))
        if curve and (opening or self.field_entry is not None):
            if self.field_entry is None or self.field_entry[0] != side:
                self.field_entry = (side, captured, captured)
            else:
                self.field_entry = (side, self.field_entry[1], captured)
        elif self.field_entry is not None and captured - self.field_entry[2] > .20:
            self.field_entry = None
        if disconnected and not tip:
            # The initial steering estimate can include the other side of a
            # gap. Act only on the connected foreground that is visible now.
            steering = clip(lateral + heading + .045 * velocity, -.55, .55)
            self.field_entry = None
        elif not tip and curve and self.field_entry is not None:
            age = captured - self.field_entry[1]
            fade = clip((0.42 - age) / .12, 0., 1.)
            # If the near stripe is already on the opposite border, retain
            # the current recovery command and let the visible near band return.
            reserve = clip((.70 + side * edge_now) / .33, 0., 1.)
            if (not self.context.alternatives and side * velocity > .20
                    and side * self.context.edge_velocity > .15):
                fade = max(fade, .85)
            turned = self.target and side * (self.target[1]-self.target[0]) >= .10 * speed
            if turned and not self.context.alternatives and side * edge_now < -.16 and side * velocity < -.20:
                fade *= clip(1. - (-side * edge_now - .16) / .18, 0., 1.)
            lead = min(0.21, max(0., side * preview)) * fade * reserve
            if lead > .035 and side * steering < lead:
                steering += clip(side * lead - steering, -.42, .42)
        elif (not tip and rows[0]-rows[2] >= 90. and abs(near-middle) <= 11.
              and abs(middle-ahead) <= 12. and abs(heading) < .14):
            # A parallel band takes modest position feedback from the first
            # offset. Avoid waiting for a long edge dwell and then pulling hard.
            modest = clip(lateral + .045*velocity, -.32, .32)
            if abs(edge_now) > .16 and steering * modest <= modest * modest:
                steering += clip(modest - steering, -.07, .07)

        # The field incident was recorded at full slider. At walking PWM
        # preserve an existing useful turn; intervene on a measured neutral or
        # contrary approach, a parallel offset, or genuinely disconnected ink.
        if high < 1.:
            # An established low-speed turn has independent evidence from the
            # whole-image head. Override it only for an observed outward loss.
            contrary = (curve and side * initial < -.09 and side * edge_now > .42
                        and side * velocity > .20 and same_branch)
            weight = 1. if contrary else high
            anchor = initial
            if disconnected:
                # Remove the old geometry override from a broken far trace,
                # while retaining the independently inferred current-image turn.
                anchor = turn
            elif abs(initial) < .06 and curve and abs(heading) > .24:
                weight = max(weight, .25)
            elif not curve and abs(edge_now) > .18 and abs(heading) < .14 and abs(initial) < .12:
                weight = max(weight, .40)
            steering = anchor + weight * (steering - anchor)

        details = dict(action="image_preview", preview_rows=rows, preview_x=measured_x,
                       baseline_turn=initial, preview_correction=steering-initial, lateral_turn=lateral,
                       heading_turn=heading, lateral_rate=velocity, disconnected_far=disconnected)
        return steering, edge_now, details

    def measured_bottom(self, bgr, path, captured):
        ctx = self.context
        span = bottom_contact(bgr, path)
        locked = ctx.direction == "yellow_through"
        if locked and not ctx.crossing.accepts_bottom(span, path[0][1]):
            span = None
        pairs = ctx.alternatives
        side = ctx.split_side
        route = ctx.fork_route
        if self.trace_bottom and not pairs and path[0][1] >= 198 and self.observation.get("support") == "stripe":
            # A robot placed at an unmarked split has no approach history.
            # Check only the foreground rows before treating it as a single line.
            pairs = connected_pair(fork_rows(bgr, self.frame_mask, path, min_row=166))
            if len(pairs) < 3 or pairs[0][0] < 198 or pairs[0][0] - pairs[-1][0] < 20:
                pairs = []
            elif locked and span is not None:
                # The order of the two arms can swap across the X. Match the
                # locked rectangle to this frame's near samples on one side.
                near = pairs[:3]
                for arm in (0, 1):
                    if all(abs(row_x(path, y) - (l, r)[arm]) <= 7.
                           and abs(row_x(path, y) - (l, r)[1-arm]) >= 12. for y,l,r in near):
                        side, route = arm, "yellow_through"
                        break
        if locked or pairs:
            self.last_fork_time = captured
        if pairs:
            if not self.trace_bottom:
                return span, None, "fork_unverified"
            if pairs[0][0] < 198:
                return span, None, "distant_fork"
            if span is None or len(pairs) < 3 or pairs[0][0] - pairs[-1][0] < 20:
                return None, None, "fork_bottom_unresolved"
            # With no chosen side, still check for fused pixels. Either arm
            # merging into its neighbour invalidates a bottom measurement.
            arm = side if side is not None else 0
            other = [(p[2-arm], p[0]) for p in pairs]
            rival = bottom_contact(bgr, other)
            primary = span if ctx.alternatives else bottom_contact(bgr, [(p[1+arm], p[0]) for p in pairs])
            if primary is None or rival is None or not (primary[1]+1 < rival[0] or rival[1]+1 < primary[0]):
                return None, None, "fork_bottom_unresolved"
            if route is None or side is None or primary != span:
                return span, None, "fork_route_unknown"
            return span, (route, side), "separate_fork"
        if locked:
            return span, None, "yellow_crossing"
        if self.trace_bottom and captured - self.last_fork_time <= .14:
            return span, None, "recent_fork"
        return span, "single", "single"

    def steer_from_bottom(self, bgr, path, speed, now, captured, dt, continuing, strength=None):
        span, route, bottom_state = self.measured_bottom(bgr, path, captured)
        anchor_x, anchor_y = path[0]
        center = (bgr.shape[1] - 1) / 2.
        x = .5 * sum(span) if span is not None else anchor_x
        error = center - x                         # positive means turn left
        fresh_bottom = (continuing and 0. < dt < .12 and span is not None
                        and self.observation.get("support") == "stripe")
        history = self.bottom_history
        if self.fork_reverse and history.route != (route if fresh_bottom else None) and self.corner_reverse:
            self.corner_reverse.reset()
        streak = history.observe(route if fresh_bottom else None, captured, error)
        fork_confirmed = bottom_state == "separate_fork" and streak >= 3
        # Use a short tangent of this same visible branch to enter bends. The
        # tangent cannot reverse a clear request from the stripe at the bottom of the image.
        end_y = anchor_y
        for (x0,y0), (x1,y1) in zip(path,path[1:]):
            if y0 <= y1 or abs(x1-x0) > 2.5*(y0-y1)+4.:
                break
            end_y = y1
        mid_y = max(end_y, anchor_y-45)
        far_y = max(end_y, anchor_y-95)
        mid_x = row_x(path, mid_y) if mid_y < anchor_y else anchor_x
        far_x = row_x(path, far_y) if far_y < mid_y else mid_x
        normalized_error = error / center
        lateral = self.profile.get("bottom_gain", 1.) * normalized_error * (.60 + .54*abs(normalized_error))
        # If this same band already comes back toward the image axis, avoid
        # driving across it. A parallel displaced band keeps the full P output.
        look_y = max(end_y, anchor_y-140)
        look_x = row_x(path, look_y) if look_y < far_y else far_x
        side = math.copysign(1., error)
        coming_back = clip(max(side*(v-anchor_x) for v in (mid_x,far_x,look_x)) / max(8.,abs(error)), 0., 1.)
        bend = stripe_bend(path, anchor_y, end_y)
        returning_px = bias = persist = 0.
        window = self.center_window
        bias_limit = self.profile.get("steady_bias_limit", 0.)
        clean = (bias_limit > 0. and span is not None and span[0]>0 and span[1]<223 and continuing
                 and self.context.direction!="yellow_through" and not self.context.alternatives)
        if not clean or (window and (window[-1][1]*error<=0. or abs(error-window[-1][1])>14.)):
            window.clear()
        if clean:
            window.append((captured,error))
            while len(window)>1 and captured-window[1][0]>=.28:
                window.popleft()
            magnitudes = [abs(e) for _,e in window]
            movement = max(magnitudes)-min(magnitudes)
            closed = max(magnitudes)-abs(error)
            # A far row pointing inward is not evidence that the bottom of the
            # tape has actually returned. Use repeated, measured same-side ink.
            persist = (clip((captured-window[0][0]-.12)/.15,0.,1.)
                       * clip((abs(error)-12.)/25.,0.,1.)
                       * clip(1.-movement/18.,0.,1.) * clip(1.-closed/6.,0.,1.))
            if bend*error < 0.:
                # A visible opposing bend has priority over extra straight-line trim.
                persist *= clip(1.-abs(bend)/.35,0.,1.)
        previous = self.bottom_sample
        if span is not None and continuing and previous is not None and .001 < dt < MAX_AGE:
            last_error, last_bias = previous
            if last_error*error > 0. and abs(last_error-error) <= max(14., .70*(span[1]-span[0])):
                # Account only for observed motion during this frame's measured age.
                closing_speed = max(0., (abs(last_error)-abs(error))/dt)
                returning_px = min(abs(error), closing_speed*(now-captured))
                # Counter a persistent lateral bias on a parallel strip. The P term
                # acts from the first reading; this bounded addition unloads on a bend.
                parallel = clip(1.-abs(anchor_x-mid_x)/18., 0., 1.) * clip(1.-abs(mid_x-far_x)/22., 0., 1.)
                ceiling = .25*parallel*(1.-coming_back)*clip(abs(error)/34.,0.,1.)*clip(1.-closing_speed/65.,0.,1.)
                ceiling = max(ceiling, bias_limit*persist)
                bias = min(ceiling, last_bias + .85*abs(normalized_error)*dt)
        self.bottom_sample = (error, bias) if span is not None else None
        unclosed = 1.-coming_back*returning_px/max(1.,abs(error))
        lateral_applied = lateral * (1.-.82*coming_back*(1.-.50*persist)) * unclosed
        tangent = (anchor_x-mid_x) / max(20.,anchor_y-mid_y)
        center_weight = clip(1.-abs(error)/14., 0., 1.)
        heading = center_weight * clip(.25*tangent + .08*(mid_x-far_x)/max(25.,mid_y-far_y), -.22, .22)
        turn = clip(lateral_applied + side*bias + heading, -1., 1.)
        # A straight sloping stripe has zero bend. A measured change of
        # tangent can start a corner before the bottom has moved to the edge.
        curve_turn = clip(.90*bend, -.52, .52)*clip(1.-abs(error)/60., 0., 1.)
        if error*curve_turn < 0.:
            remaining = abs(error) - coming_back*returning_px
            protect = clip((remaining-10.)/8., 0., 1.)
            budget = .52*(1.-protect) + .50*abs(turn)*protect
            curve_turn = math.copysign(min(abs(curve_turn),budget),curve_turn)
        center_extra = history.center_turn(self.center_gain)
        turn = clip(turn + curve_turn + center_extra, -1., 1.)
        if self.rejoin is not None:
            contact_key = rejoin_contact_key(self.context, bottom_state, route, span, path, strength) if fresh_bottom else None
            ordinary = turn
            turn, rejoin_phase, predicted = self.rejoin.steer(
                contact_key, captured, error, dt, now - captured, tangent, bend, ordinary, heading + curve_turn)
        # Ramp the available outer PWM only. The differential always has this
        # frame's sign, even when it changes sides or the speed slider drops.
        previous_outer = max(self.target) if self.target is not None else 0.
        elapsed = dt if self.control_time is None else now-self.control_time
        outer = min(speed, previous_outer + 2.6*max(0., elapsed))
        inner = outer * (1.-abs(turn))
        if self.corner_reverse is not None:
            reason = bottom_state
            if not fresh_bottom:
                reason = "no_fresh_bottom"
            elif outer != speed:
                reason = "speed_ramp"
            elif bottom_state == "separate_fork" and (not self.fork_reverse or not fork_confirmed):
                reason = "fork_unconfirmed"
            elif self.fork_reverse and bottom_state == "single" and streak < 3:
                reason = "bottom_unconfirmed"
            elif bottom_state == "single" or fork_confirmed:
                reason = ("eligible" if anchor_y - end_y >= 30. and side*(anchor_x-mid_x) >= 5.
                          else "no_outward_tangent")
            inner, phase = self.corner_reverse.inner_pwm(captured, turn, error, outer, inner, reason == "eligible")
        pair = (inner,outer) if turn >= 0. else (outer,inner)
        if self.corner_reverse is not None and self.target is not None:
            if any(prior < 0. < value for prior,value in zip(self.target,pair)):
                pair = tuple(0. if prior < 0. < value else value for prior,value in zip(self.target,pair))
                phase = "neutral_exit"
        self.control_time = now
        self.target = list(pair)
        self.cause = "tracking"
        contact = None if span is None else dict(x=x, y=223, span=list(span),
                      clipped=span[0]==0 or span[1]==223)
        self.observation["bottom_contact"] = contact
        if self.trace_bottom and bottom_state == "separate_fork" and span is not None:
            self.observation["path"] = [(x, 223)] + path
        if self.trace_bottom:
            self.observation.update(bottom_source=bottom_state, bottom_streak=streak, fork_confirmed=fork_confirmed)
        self.choice = dict(action="bottom_center" if contact is not None else "visible_segment",
                           target_x_px=center, bottom_error_px=error if contact is not None else None,
                           control_x_px=x, control_y_px=223 if contact is not None else anchor_y,
                           lateral_turn=lateral_applied, heading_turn=heading, turn=turn,
                           curve_turn=curve_turn, measured_persistence=persist, return_fraction=coming_back, returning_px=returning_px, persistent_turn=side*bias,
                           inner_steering_reduction=abs(pair[1]-pair[0]), common_pwm_reduction=0.)
        if self.rejoin is not None:
            self.choice.update(rejoin_state=rejoin_phase, rejoin_contact=contact_key,
                               projected_error_px=predicted, rejoin_trim=self.rejoin.trim,
                               rejoin_turn_delta=turn-ordinary)
        if self.trace_bottom:
            self.choice.update(center_return_turn=center_extra)
        if self.corner_reverse is not None:
            self.choice.update(inner_reverse_phase=phase, inner_reverse_pwm=min(0., min(pair)))
            if self.trace_bottom:
                self.choice["inner_reverse_reason"] = reason if reason != "eligible" else (
                    "below_demand" if phase == "idle" else phase)
        return pair, "외곽선 추종"

    def step(self,bgr,speed,now,captured,strength=None,frame_marker=None):
        if (bgr is None or bgr.shape!=(224,224,3) or bgr.dtype!=np.uint8
                or not np.isfinite([speed,now,captured]).all() or not 0 < speed <= 1
                or not 0 <= now-captured < MAX_AGE
                or (self.last_capture is not None and captured<=self.last_capture)):
            self.stop("invalid_or_stale")
            return None,"새 영상 대기"
        if self.last_capture is not None and captured-self.last_capture>=MAX_AGE:
            self.stop("capture_gap")
        self.last_capture=captured
        turn=getattr(self,"frame_turn",None)
        if turn is None or not math.isfinite(turn) or abs(turn)>1.001:
            self.stop("invalid_turn")
            return None,"회전 추론 대기"
        tick=time.monotonic()
        old=self.raw_path
        threshold=self.profile.get("track_probability",.6)
        pigment=self.profile.get("pigment_model")
        if strength is None:strength=image_stripe(bgr)
        path,kind=visible_path(bgr,self.frame_mask,old,threshold,pigment,strength)
        if not path and kind=="unconfirmed_ink" and self.count>=3:
            path=reflected_tape(bgr,self.frame_mask,old,threshold,pigment,strength)
            if path:
                kind="reflected_stripe"
        self.trace_ms=1000*(time.monotonic()-tick)
        ctx_tick=time.perf_counter()
        self.context_ms=0.
        if path and self.count<3 and boundary_only(bgr,path):
            path,kind=[],"mat_boundary"
        if path and old and abs(path[0][0]-old[0][0])>76. and not same_strip(path,old,72.):
            self.stop("scene_change")
            old=[]
        raw_path=path
        if path:
            chosen_path=self.context.observe(bgr,self.frame_mask,path,captured,kind=="stripe",frame_marker)
            if not chosen_path:
                # The current camera still sees a competing arm. Clear motor
                # history, then wait for fresh ink belonging to the rectangle.
                crossing = self.context.crossing
                self.stop("outer_not_visible")
                self.context.crossing = crossing
                return None, "네모 본선 확인 중"
        self.context_ms=1000*(time.perf_counter()-ctx_tick)+(frame_marker[1] if frame_marker else 0.)
        if not path:
            self.stop(kind)
            return None,"트랙 대기"
        x,y=path[0]
        edge=(112.-x)/112.
        history=self.edge_sample
        dt=captured-history[0] if history else 0.
        fresh=history is not None and 0 < dt < MAX_AGE
        tip=kind in ("edge_tip","corner_tip")
        continuing=fresh and (same_strip(path,old) or (tip and history[1]*edge>.62))
        if kind=="corner_tip" and turn*edge<.48 and not (continuing and history[2]*edge>.32):
            self.stop("unconfirmed_corner")
            return None,"트랙 대기"
        mid=min(path,key=lambda p:abs(p[1]-(y-50)))
        far=min(path,key=lambda p:abs(p[1]-(y-105)))
        slope=(x-mid[0])/max(12.,y-mid[1])
        exit_slope=(mid[0]-far[0])/max(20.,mid[1]-far[1])
        tangent=clip(.68*edge + .95*slope + .34*exit_slope,-1.,1.)
        trend=clip((edge-history[1])/dt,-2.,2.) if continuing else 0.
        previous_chosen = self.path
        self.path=chosen_path
        self.raw_path=raw_path
        self.count=min(3,self.count+1)
        self.edge_sample=(captured,edge,tangent)
        ctx_tick=time.perf_counter()
        n206,m166,f86=(row_x(chosen_path,row) for row in (206.,166.,86.))
        stable=self.context.update(captured,edge,tangent,n206,m166,f86,continuing)
        self.context_ms+=1000*(time.perf_counter()-ctx_tick)
        self.observation=dict(path=chosen_path,support=kind,consecutive=self.count,preview_turn=float(turn),
                              segment=self.context.segment,direction=self.context.direction,travel_direction=self.context.travel_direction,
                              fork_bands=self.context.alternatives,landmark=self.context.landmark)
        if self.count<3:
            self.cause="reacquire"
            return None,"트랙 확인 {}/3".format(self.count)
        if self.profile.get("steering_policy") == "bottom_center":
            return self.steer_from_bottom(bgr, chosen_path, speed, now, captured, dt, continuing, strength)
        # A front-mounted lens often sees a good curve near an edge. Intervene on conflicting
        # current evidence, or an observed rapid loss, rather than centering every valid bend.
        local = .62*math.copysign(max(0.,abs(edge)-.14),edge)+1.12*slope
        steering = .975*turn+.025*clip(local,-1.,1.) if kind in ("stripe","reflected_stripe") else .965*turn+.035*clip(local,-1.,1.)
        coherent = y-far[1]>=40 and len(path)>=5
        state = getattr(self,"drift_rate",0.) if continuing else 0.
        rate = .52*state+.48*trend
        self.drift_rate = rate
        risk = max(abs(edge),abs(edge+.14*rate))
        sign = math.copysign(1.,tangent)
        deeper = coherent and (x-far[0])*sign>24 and min(far[0],224-far[0])<85
        previous_sign = continuing and history[2]*tangent>0
        wrong = sign*turn < .04 and abs(tangent)>.18
        # Intercept a clearly outward trajectory. A branch whose far end points back into
        # the image is allowed to use the learned preview.
        distance=0.
        if self.bank is not None:
            delta=self.bank-np.asarray(descriptor(path,turn),dtype=np.float32)
            distance=float(np.sqrt(np.min(np.sum(delta*delta,axis=1))))
        unfamiliar=self.bank is None or distance>self.radius
        if not continuing:
            self.unusual_until=0.
        if unfamiliar and coherent:
            self.unusual_until=captured+.42
        evidence=self.unusual_until>=captured
        conflict = evidence and previous_sign and wrong and ((risk>.32 and edge*sign>.10 and rate*sign>.03)
                    or (deeper and (rate*sign>.15 or abs(tangent)>.39)))
        last_guard = getattr(self,"recapture",0.) if continuing else 0.
        if conflict:
            last_guard = sign*(captured+.32)
        held = last_guard and math.copysign(1.,last_guard)==sign and abs(last_guard)>captured and abs(tangent)>.11
        self.recapture=last_guard
        fast_loss = evidence and previous_sign and risk>.37 and edge*rate>.16 and edge*tangent>0
        recenter = evidence and previous_sign and abs(edge)>.72 and abs(turn)<.36 and edge*tangent>0 and abs(slope)<.32
        danger = bool(conflict or held or fast_loss or recenter)
        if danger:
            correction=clip(.28+.48*abs(tangent)+.30*abs(edge)+.16*max(0.,rate*sign),0.,1.)
            steering=sign*max(sign*steering,correction)
        # At a real corner, the visible exit can slide toward an image edge while
        # the near section is still centered. Confirm the continuing change at a fixed image row.
        exit_x=row_x(path,105.)
        opposing=bool(continuing and coherent and exit_x is not None and abs(x-exit_x)>37
                      and (x-exit_x)*sign>0 and sign*turn<-.18 and sign*(112-exit_x)>7)
        b=self.bend
        if not opposing:
            self.bend=None
        elif b is None or b[0]!=sign:
            self.bend=(sign,captured,exit_x)
        elif captured-b[1]>=.22 and sign*(b[2]-exit_x)>14:
            steering=sign*max(sign*steering,clip(.12+.26*abs(tangent)+.10*abs(edge),.12,.44))
        early_turn = self.bend_preview(path, continuing and kind == "stripe", captured)
        if early_turn and (math.copysign(1., early_turn) * steering > .08
                           or (early_turn * steering < 0. and (danger or abs(steering) > .52))):
            early_turn = 0.
        advanced = bool(early_turn and math.copysign(1., early_turn) * steering < abs(early_turn))
        if advanced:
            steering = early_turn
        # A continuously opening marked corner has priority over a conflicting learned preview.
        fork_entry=self.context.direction in ("red_approach", "orange_approach")
        corner_cue=stable and coherent and fork_entry and (
            self.context.alternatives or (f86 is not None and sign*(112.-f86)>4.
            and sign*(x-f86)>2.) or (self.context.landmark=="red" and edge*sign>.035))
        if corner_cue and sign*steering<.08 and unfamiliar and abs(edge)>.45:
            steering=sign*clip(.12+.35*abs(tangent),.12,.65)
        high=clip((speed-.40)/.35,0.,1.)
        pursuit_tick=time.perf_counter()
        if kind in ("stripe","reflected_stripe") and self.context.ground:
            gain=self.profile.get("low_pursuit_gain",.72)*(1.-high)+self.profile.get("pursuit_gain",1.)*high
            ground=self.context.pursuit(chosen_path,speed,self.target,gain,
                                        self.profile.get("response_lead_s",.17))
            if ground is not None:
                mix=self.profile.get("near_mix",.08)*(1.-high)+self.profile.get("pursuit_mix",1.)*high
                # Follow the selected branch using its present near section. A fork seen
                # beyond the forward-mounted camera need not already be under the chassis.
                near_delta = 0.
                if chosen_path is not raw_path:
                    for raw_x, raw_y in path:
                        if raw_y < 156:
                            break
                        selected_x = row_x(chosen_path, raw_y)
                        if selected_x is not None:
                            near_delta = max(near_delta, abs(raw_x - selected_x))
                mix=max(mix,min(1.,near_delta/42.))
                # At low speed, commit the ground-space correction when the actual branch
                # occupies the near border and differs from the initially traced stripe.
                imminent=(near_delta>12. and abs(chosen_path[0][0]-112.)>83.
                          and self.context.split_side is not None)
                low_limit=self.profile.get('edge_correction_limit',.12) if imminent else 0.
                change=mix*(ground-steering)
                limit=low_limit*(1.-high)+2.*high
                steering+=clip(change,-limit,limit)
        self.context_ms+=1000*(time.perf_counter()-pursuit_tick)
        if high and self.context.direction in ('red_approach','orange_approach') and self.context.branches:
            latest=self.context.branches[-1]
            if captured-latest[0]<.30 and chosen_path and continuing:
                cx,cy=chosen_path[0];inner_x=row_x(chosen_path,cy-25.)
                if inner_x is not None:
                    side=1. if cx<112. else -1.
                    margin=min(cx,223.-cx)
                    if margin<70. and side*(112.-inner_x)>48.:
                        need=clip((70.-margin)/48.,0.,1.)
                        steering=side*max(side*steering, high*self.profile.get('fork_torque',.60)*need)
        predicted=edge+.07*trend
        if tip or (y>170 and steering*edge>0 and abs(predicted)>.89):
            guard=clip((abs(predicted)-.89)/.10,0.,1.)
            steering=math.copysign(max(steering*math.copysign(1.,edge),.92 if tip else guard,guard),edge)
        field = self.profile.get("steering_policy") == "image_preview"
        if field:
            tick = time.perf_counter()
            steering, edge_now, preview_details = self.field_steering(
                chosen_path, previous_chosen, continuing, kind, turn, dt, captured, speed, high, steering, strength)
            self.context_ms += 1000. * (time.perf_counter() - tick)
        if abs(steering)<(.045 - .020*high if field else .045):
            steering=0.
        self.choice=dict(action="image_follow",turn=float(steering),optical_turn=float(tangent),
                         support=kind,continued=bool(continuing),geometric_override=danger,shape_distance=distance,
                         early_bend=advanced)
        if field:
            self.choice.update(preview_details)
        fraction=abs(steering)
        outer=speed
        floor=.04 if danger else self.profile.get("floor_compensation",.25)*(1.-high)
        inner=outer*(floor+(1.-floor)*(1.-fraction)/(1.+fraction))
        if fraction>.98:
            inner=0.
        pair=(inner,outer) if steering>=0 else (outer,inner)
        trim = 0.
        if not field or high < 1.:
            trim = self.offset_trim(path, continuing and kind == "stripe", tangent, captured)
            if field:
                trim *= 1. - high
        if trim * steering < 0.:
            trim = 0.
        if trim > 0.:
            pair = (pair[0] * (1. - trim), pair[1])
        elif trim < 0.:
            pair = (pair[0], pair[1] * (1. + trim))
        self.choice["offset_inner_reduction"] = float(trim)
        self.choice["inner_steering_reduction"]=abs(pair[1]-pair[0])
        # Extra speed reduction needs measured outward motion after the preceding steer.
        corrective=self.target and (self.target[1]-self.target[0])*edge>0.
        rate=self.context.edge_velocity
        threatened=continuing and corrective and edge*tangent>0. and edge*rate>0.
        urgency=clip((abs(edge+.16*rate)-.72)/.30,0.,1.) if threatened else 0.
        reduction=self.common_gain*urgency*clip(abs(rate)/1.5,0.,1.)
        self.choice["common_pwm_reduction"]=.5*sum(pair)*reduction
        self.choice["outer_target_before_extra"]=float(max(pair))
        self.choice["context_ms"]=self.context_ms
        self.choice["corner_cue"]=bool(corner_cue)
        pair=tuple(v*(1.-reduction) for v in pair)
        if self.target is not None and self.control_time is not None:
            delta=clip(max(0.,now-self.control_time)*(3.4 if danger else 2.6),.015,.20 if danger else .16)
            delta*=1.+high*1.5
            if field and not tip and abs(edge_now) < .84:
                # Ordinary steering changes need a few capture intervals. A
                # confirmed clipped tip retains immediate recovery authority.
                smooth = min(delta, max(.008, (now-self.control_time)*3.6*speed))
                delta += high * (smooth - delta)
            pair=tuple(clip(v,old_v-delta,old_v+delta) for old_v,v in zip(self.target,pair))
        elif fresh and (field or (self.context.ground and (tip or abs(edge)>.28 or abs(steering)>.18))):
            # Start from the last transmitted zero. Preserve the requested turning ratio.
            cap=max(.015,dt*2.6)
            scale=min(1.,cap/max(max(pair),1e-6))
            pair=tuple(v*scale for v in pair)
        self.target=[float(clip(v,0.,speed)) for v in pair]
        self.control_time=now
        self.cause="tracking"
        return tuple(self.target),"외곽선 추종"
