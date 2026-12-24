"""Causal stripe and landmark observations for the printed mat. All coordinates are camera pixels."""
from collections import deque
import ctypes
import os
from pathlib import Path
import platform
import math

import cv2
import numpy as np


ROWS = np.arange(216, 35, -5, dtype=np.int32)
MARKERS = ('red', 'orange', 'yellow', 'green', 'blue')


def load_features():
    folder = Path(__file__).resolve().parent
    library = folder / ("mat_features.dll" if os.name=="nt" else "mat_features.so")
    if not library.is_file() or (os.name!="nt" and platform.machine().lower() not in ("aarch64","arm64")):
        return None
    lib = ctypes.CDLL(str(library))
    pointer = ctypes.c_void_p
    lib.mat_marker_bgr.argtypes = [pointer]
    lib.mat_marker.argtypes = [pointer]
    lib.mat_fork_bands.argtypes = [pointer,pointer,pointer,pointer,pointer,ctypes.c_int,pointer,ctypes.c_int]
    lib.mat_trace.argtypes = [pointer, pointer, pointer, ctypes.c_int, pointer]
    return lib


FEATURES = load_features()


def trace_camera_rows(keep, outer, history):
    if FEATURES is None or keep.shape != (224,224) or outer.shape != keep.shape:
        return None
    if len(history) and (history.ndim != 2 or history.shape[1] != 2):
        return None
    keep = np.ascontiguousarray(keep, dtype=np.bool_)
    ink = np.ascontiguousarray(outer, dtype=np.float32)
    prior = np.ascontiguousarray(history, dtype=np.float64)
    result = np.empty((19,2), dtype=np.int32)
    count = FEATURES.mat_trace(keep.ctypes.data, ink.ctypes.data, prior.ctypes.data,
                               len(prior), result.ctypes.data)
    if count < 0:
        return None
    return [(x*.5, y) for x,y in result[:count].tolist()]


def bound(x, low=0., high=1.):
    return max(low, min(high, x))


def marker(bgr):
    if (FEATURES is not None and bgr.dtype == np.uint8 and bgr.shape == (224,224,3)
            and bgr.flags.c_contiguous):
        index = FEATURES.mat_marker_bgr(bgr.ctypes.data)
        return MARKERS[index] if index >= 0 else None
    thumb = cv2.resize(bgr, (28, 28), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(thumb, cv2.COLOR_BGR2HSV)
    if FEATURES is not None:
        index=FEATURES.mat_marker(hsv.ctypes.data)
        return MARKERS[index] if index>=0 else None
    h, s, v = cv2.split(hsv)
    colored = (s >= 74) & (v >= 76)
    # One histogram avoids traversing the frame for each colored patch.
    hist = np.bincount(h[colored], minlength=180)
    counts = (hist[:9].sum() + hist[174:].sum(), hist[9:20].sum(), hist[20:39].sum(),
              hist[40:89].sum(), hist[104:141].sum())
    best = int(np.argmax(counts))
    return MARKERS[best] if counts[best] > 28 else None


def boundary_only(bgr, path):
    """At restart, distinguish carpet/white transitions from ink with a visible second flank."""
    pts = np.asarray(path, dtype=int)
    if len(pts) < 3:
        return False
    x, y = pts.T
    if np.ptp(x) < 4 or np.ptp(y) < 6:
        return False
    # A genuine clipped stripe can have only one flank: require positive evidence of carpet.
    valid = (x >= 18) & (x <= 205)
    if valid.sum() < 3:
        return False
    x, y = x[valid], y[valid]
    center = bgr[y,x].mean(axis=1)
    if float(np.median(center)) < 62.:
        return False
    # Nearby parallel ink can darken a distant flank. Inspect the two immediate shoulders
    # before treating a high-texture, one-sided transition as carpet.
    local = np.zeros_like(center)
    for radius in (8,12,18,25,34,44):
        valid = (x >= radius + 1) & (x <= 222-radius)
        if not valid.any():continue
        xx,yy=x[valid],y[valid]
        contrast = np.minimum(bgr[yy,xx-radius].mean(axis=1),bgr[yy,xx+radius].mean(axis=1)) - center[valid]
        local[valid] = np.maximum(local[valid],contrast)
    if np.count_nonzero(local>np.maximum(48.,.65*center))>=max(3,int(np.ceil(.5*len(x)))):
        return False
    contrasts, texture = [], []
    for side in (-1, 1):
        xi = x + side * 16
        samples = bgr[y[:,None], xi[:,None] + np.arange(-2,3)].mean(axis=2)
        contrasts.append(float(np.median(samples[:,2] - center)))
        texture.append(float(np.mean(abs(np.diff(samples,axis=1)))))
    dark = int(contrasts[1] < contrasts[0])
    bright = 1-dark
    return (contrasts[bright] > 42. and contrasts[dark] < .60 * contrasts[bright]
            and texture[dark] > 3. and texture[dark] > 1.50 * max(1.,texture[bright]))



def fork_rows(bgr, mask, path, min_row=0):
    """Independently locate two dark bands in the same row, including one clipped by the lens."""
    if len(path) < 4:
        return []
    px = np.array(path)
    ys = ROWS[(ROWS <= px[0, 1]) & (ROWS >= max(min_row, px[-1, 1]))]
    if len(ys) < 3:
        return []
    strip = bgr[ys]
    gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
    if FEATURES is not None and mask.shape == (3,56,56) and bgr.shape == (224,224,3) and bgr.dtype == np.uint8:
        ref = np.interp(ys,px[::-1,1],px[::-1,0])
        prob = np.ascontiguousarray(mask,dtype=np.float32)
        result = np.empty((40*len(ys),3),dtype=np.int32)
        count = FEATURES.mat_fork_bands(strip.ctypes.data,gray.ctypes.data,prob.ctypes.data,
                                        ys.ctypes.data,ref.ctypes.data,len(ys),result.ctypes.data,len(result))
        return [(y,.5*l,.5*r) for y,l,r in result[:count].tolist()]
    # The connecting white gap distinguishes a split from two responses on one black stripe.
    level = min(96., max(42., float(gray[:, ::12].mean()) * .66))
    b, g, r = cv2.split(strip)
    spread = cv2.subtract(cv2.max(cv2.max(b,g),r), cv2.min(cv2.min(b,g),r))
    dark = (gray < level) & (spread < 48)
    edges = np.diff(np.pad(dark.astype(np.int8), ((0, 0), (1, 1)), 'constant'), axis=1)
    rowids, starts = np.nonzero(edges == 1)
    _, ends = np.nonzero(edges == -1)
    width = ends - starts
    valid = (width >= 3) & (width <= 69)
    rowids, starts, ends = rowids[valid], starts[valid], ends[valid]
    xs = (starts + ends - 1) * .5
    confidence = np.maximum(mask[1], mask[2])[ys[rowids] // 4, xs.astype(int) // 4]
    valid = confidence > .42
    idx, lo, hi, xs = rowids[valid], starts[valid], ends[valid], xs[valid]
    if len(xs) < 2:
        return []
    a = np.flatnonzero((idx[1:] == idx[:-1]) & (lo[1:] - hi[:-1] >= 3)
                       & (xs[1:] - xs[:-1] >= 13) & (xs[1:] - xs[:-1] <= 104))
    ref = np.interp(ys, px[::-1, 1], px[::-1, 0])
    pairs = []
    for j in a:
        row = int(ys[idx[j]])
        if min(abs(xs[j] - ref[idx[j]]), abs(xs[j+1] - ref[idx[j]])) <= 16:
            pairs.append((row, float(xs[j]), float(xs[j+1])))
    return pairs


def connected_pair(pairs):
    if len(pairs) < 2:
        return []
    # Keep the longest spatially connected pair. Row-by-row switching across a white gap
    # produces an impossible zigzag when the two ink bands overlap again at the crossing.
    groups = []
    for row, left, right in pairs:
        if (not groups or not 0 < groups[-1][-1][0] - row <= 10 or
                max(abs(groups[-1][-1][1] - left), abs(groups[-1][-1][2] - right)) > 27):
            groups.append([])
        groups[-1].append((row, left, right))
    return max(groups, key=len)


def branch_path(path, pairs, side, trace_bottom=False):
    group = connected_pair(pairs)
    if len(group) < 2:
        return path, []
    bottom, top = group[0][0], group[-1][0]
    top_x = group[-1][1 + side]
    # The two-band scan measures at 5 px intervals, the initial trace at 10 px.
    # Keep those actual samples, including the last few visible pixels at an edge.
    # At a near split the initial trace can end on the competing arm. Extend
    # the chosen branch from its own measured rows in bottom_contact().
    chosen = [] if trace_bottom and bottom >= 198 else [(x, y) for x, y in path if y > bottom]
    chosen.extend((pair[1 + side], pair[0]) for pair in group)
    for x, y in path:
        if y >= top:
            continue
        if (top_x < 15 or top_x > 209) and abs(x - top_x) > 15:
            break
        chosen.append((x, y))
    return (chosen if len(chosen) >= 3 else path), group


# The printed rectangle runs through the yellow X. Fit the current ink in a
# narrow neighbourhood of the branch seen on entry. The guide produces no
# points by itself; each reported row must have a measured strip in this frame.
CROSS_T = (ROWS.astype(np.float64) - 126.)/90.
CROSS_BASIS = np.column_stack((np.ones_like(CROSS_T), CROSS_T, CROSS_T*CROSS_T))


def fit_outer_guide(matrix, xs, prior, weights):
    penalty = np.array([.4, 1.2, 4.])
    return np.linalg.solve(matrix.T @ (weights[:,None]*matrix) + np.diag(penalty),
                           matrix.T @ (weights*xs) + penalty*prior)


def outer_cross_section(bgr, mask, guide, previous_rows, entry_bend):
    strip = bgr[ROWS]
    gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
    b,g,r = cv2.split(strip)
    spread = cv2.subtract(cv2.max(cv2.max(b,g),r),cv2.min(cv2.min(b,g),r))
    ink = (gray < min(110., max(69., float(np.mean(gray[:,::8]))*.72))) & (spread < 46)
    edges = np.diff(np.pad(ink.astype(np.int8),((0,0),(1,1))),axis=1)
    row, left = np.nonzero(edges==1)
    _, after = np.nonzero(edges==-1)
    right = after-1
    width = after-left
    mid = (left+right)*.5
    nominal = 5.+.091*ROWS[row]
    # A clipped strip's visible midpoint is biased inward. Account for its
    # missing half only while finding the branch; return actual ink below.
    centers = np.where(left==0, right-nominal*.5, np.where(right==223, left+nominal*.5, mid))
    support = np.maximum(mask[1],mask[2])[ROWS[row]//4,mid.astype(int)//4]
    allowed = (width>=2) & (width<=70) & (support>=.23)
    prediction = CROSS_BASIS @ guide
    distance = abs(centers-prediction[row])
    clipped = (left==0) | (right==223)
    # Only pixels observed on the previous frame may move the search curve.
    # An adjacent S entering below an out-of-view line supplies no such anchor.
    anchors = np.flatnonzero(allowed & previous_rows[row] & (width<1.55*nominal+2.)
                             & (distance<=np.where(clipped, 11., 22.)))
    if len(anchors)<4:
        return [], guide
    # Use at most one band per row and downweight points on a merged or
    # competing stripe. The previous frame is a search prior, never an output.
    order = anchors[np.argsort(distance[anchors],kind="mergesort")]
    unique = order[np.unique(row[order],return_index=True)[1]]
    if len(unique)<4 or np.ptp(ROWS[row[unique]])<20:
        return [], guide
    mat = CROSS_BASIS[row[unique]]
    xs = centers[unique]
    updated = guide
    prior = guide.copy()
    prior[2] = entry_bend
    for _ in range(2):
        residual = abs(xs-mat @ updated)
        weights = 1./(1.+(residual/6.)**2)
        updated = fit_outer_guide(mat,xs,prior,weights)
    fit = (CROSS_BASIS @ updated)[row]
    projected = np.clip(fit,left,right)
    narrow = width < 1.55*nominal+2.
    offscreen = (fit<0.) | (fit>223.)
    edge_ok = clipped & (abs(centers-fit)<=6.) & (abs(projected-fit)<=nominal*.55)
    good = allowed & (((abs(projected-fit)<=4.) & ~offscreen) | edge_ok) & (~narrow | (abs(centers-fit)<=9.))
    candidates = np.flatnonzero(good)
    if not len(candidates):
        return [], guide
    cost = abs(projected-fit) + .2*abs(centers-fit)
    order = candidates[np.argsort(cost[candidates],kind="mergesort")]
    picked = order[np.unique(row[order],return_index=True)[1]]
    # Wide ink at the X cannot define the width or the center of one arm.
    # Keep its crossing pixels between measured sections only.
    solid = picked[narrow[picked]]
    if len(solid)<4 or np.ptp(ROWS[row[solid]])<20:
        return [], guide
    picked = picked[(row[picked]>=min(row[solid])) & (row[picked]<=max(row[solid]))]
    # Keep one connected run. A second fragment which reappears lower in
    # the image after the exterior leaves the lens can belong to the S.
    parts = np.split(picked, np.flatnonzero(np.diff(row[picked])>2)+1)
    picked = max(parts, key=lambda part: (int(np.sum(previous_rows[row[part]])),len(part)))
    if len(picked)<4 or np.ptp(ROWS[row[picked]])<20:
        return [], guide
    points = [(float(mid[i] if narrow[i] else projected[i]), int(ROWS[row[i]])) for i in picked]
    return points, updated


class YellowCrossing:
    def __init__(self):
        self.reset()

    def reset(self):
        self.seed = None
        self.guide = None
        self.rows = np.zeros(len(ROWS),dtype=bool)
        self.entry_bend = 0.
        self.last_seen = self.last_ink = -float('inf')

    def remember(self, rows, now):
        if len(rows)>=7 and rows[0][0]>=146 and rows[0][0]-rows[-1][0]>=30:
            self.seed = (now, rows)

    def reacquire_from_trace(self, image, mask, raw):
        # At the X the two arms can merge into one wide band. Re-anchor only
        # when the independent current trace overlaps the previously measured
        # near arm. Upper-only agreement cannot identify an off-screen bottom.
        if len(raw)<7 or raw[0][1]<196 or raw[0][1]-raw[-1][1]<90:
            return [], self.guide
        pts = np.asarray(raw)
        rows = (ROWS<=pts[0,1]) & (ROWS>=pts[-1,1])
        seen = rows & self.rows & (ROWS>=136)
        if seen.sum()<5 or np.ptp(ROWS[seen])<30 or ROWS[seen].max()<196:
            return [], self.guide
        xs = np.interp(ROWS[seen],pts[::-1,1],pts[::-1,0])
        predicted = CROSS_BASIS[seen] @ self.guide
        delta = np.abs(xs-predicted)
        if (not 12.<predicted[0]<211. or delta[0]>16.
                or np.count_nonzero(delta<=13.)<.60*len(delta)):
            return [], self.guide
        xs = np.interp(ROWS[rows],pts[::-1,1],pts[::-1,0])
        mat = CROSS_BASIS[rows]
        line = np.polyfit(CROSS_T[rows],xs,1)
        prior = np.array([line[1],line[0],self.entry_bend])
        fit = fit_outer_guide(mat,xs,prior,1./(1.+((xs-mat@prior)/8.)**2))
        if np.mean(abs(xs-mat@fit)<=10.) < .75:
            return [], self.guide
        path, fit = outer_cross_section(image,mask,fit,rows,self.entry_bend)
        if not path or path[0][1]<196 or path[0][1]-path[-1][1]<75:
            return [], self.guide
        return path, fit

    def accepts_bottom(self, span, near_y):
        if span is None or near_y < 211 or self.guide is None:
            return False
        # The X can produce a single wide black blob on the last image row.
        # Verify its measured midpoint against the visible part of the same
        # stripe. Never send a projected bottom coordinate to the controller.
        t = (223.-126.)/90.
        x = self.guide[0] + t*(self.guide[1]+t*self.guide[2])
        half = .5*(5.+.091*223.)
        left, right = max(0., x-half), min(223., x+half)
        return right>left and abs(.5*(span[0]+span[1]-left-right)) <= 8.

    def follow(self, image, mask, marker_now, landmark, now, raw=()):
        if self.guide is None:
            if landmark!='yellow' or marker_now!='yellow' or self.seed is None or now-self.seed[0]>=.20:
                return None
            pts = np.asarray(self.seed[1])
            t = (pts[:,0]-126.)/90.
            matrix = np.column_stack((np.ones_like(t),t,t*t))
            linear = np.polyfit(t,pts[:,1],1)
            guide = np.array([linear[1],linear[0],0.])
            self.guide = fit_outer_guide(matrix,pts[:,1],guide,np.ones_like(t))
            self.entry_bend = self.guide[2]
            self.rows = np.isin(ROWS,pts[:,0])
            self.last_ink = now
            self.seed = None
        if marker_now=='yellow':
            self.last_seen = now
        if now-self.last_seen>.18:
            self.reset()
            return None
        points, coeff = outer_cross_section(image,mask,self.guide,self.rows,self.entry_bend)
        if not points:
            points, coeff = self.reacquire_from_trace(image,mask,raw)
        if points and now-self.last_ink >= .20 and (len(points)<12 or points[0][1]-points[-1][1]<75):
            # After a missed exterior, require a longer freshly measured stripe
            # before rebuilding the normal three-frame start gate.
            return []
        if points:
            self.guide = coeff
            self.rows = np.isin(ROWS,[y for x,y in points])
            self.last_ink = now
        return points


class MatContext:
    def __init__(self, profile):
        self.trace_bottom = bool(profile.get("verified_fork_bottom"))
        self.follow_outer = profile.get('junction_policy') == 'yellow_through'
        self.mode = profile.get('context_mode', 'landmarks')
        self.ttl = float(profile.get('marker_seconds', 1.5))
        self.heading_ttl = float(profile.get('direction_seconds',self.ttl))
        self.history = deque(maxlen=80)
        self.branches = deque(maxlen=80)
        ground = profile.get('ground_projection')
        self.ground = {}
        if ground:
            # Image samples are half-pixel stripe centers. Expand once on startup.
            columns = np.arange(447, dtype=float) / 2.
            for row, table in zip(ground['rows'], ground['ground']):
                values = np.asarray(table, dtype=float).T
                self.ground[int(row)] = list(zip(np.interp(columns,ground['columns'],values[0]),
                                                  np.interp(columns,ground['columns'],values[1])))
        self.reset()

    def reset(self):
        self.crossing = YellowCrossing() if self.follow_outer else None
        self.history.clear()
        self.edge_velocity = 0.
        self.branches.clear()
        self.pending = self.landmark = self.last_marker = None
        self.hits = 0
        self.mark_time = self.cross_time = -float('inf')
        self.segment = 'unknown'
        self.direction = 'unknown'
        self.travel_direction = 'unknown'
        self.heading_anchor = None
        self.anchor_time = -float('inf')
        self.travel_time = -float('inf')
        self.alternatives = []
        self.fork_route = None
        self.split_side = None

    def observe(self, bgr, mask, path, now, stripe, frame_marker=None):
        self.alternatives = []
        self.fork_route = None
        if not stripe and (self.crossing is None or self.crossing.guide is None):
            self.direction = 'unknown'
            return path
        # Sample current features once. Only the landmark variant keeps a confirmed sequence.
        use_marks = self.mode == 'landmarks'
        visible = frame_marker[0] if frame_marker is not None else marker(bgr)
        if now - self.travel_time > self.heading_ttl:
            self.travel_direction = 'unknown'
        if now - self.mark_time > self.ttl:
            self.landmark = self.last_marker = None
        if visible == self.pending:
            self.hits = min(3, self.hits + 1)
        else:
            self.pending, self.hits = visible, 1
        if use_marks and visible and self.hits >= 3:
            if visible != self.landmark:
                self.last_marker, self.landmark = self.landmark, visible
            order = ('red','yellow','orange','green','blue')
            if self.heading_anchor != visible:
                self.travel_direction = 'unknown'
                if self.heading_anchor and now-self.anchor_time <= self.heading_ttl:
                    step = (order.index(visible)-order.index(self.heading_anchor)) % len(order)
                    self.travel_direction = {1:'red_to_yellow',4:'yellow_to_red'}.get(step,'unknown')
            if self.travel_direction != 'unknown':
                self.travel_time = now
            self.heading_anchor, self.anchor_time = visible, now
            self.mark_time = now
            if visible == 'yellow':
                self.cross_time = now
        cue = self.landmark if use_marks else visible
        self.direction = 'unknown'
        if self.crossing is not None:
            crossing = self.crossing.follow(bgr,mask,visible,self.landmark,now,path)
            if crossing is not None:
                self.direction = "yellow_through"
                self.split_side = None
                return crossing
        if not stripe:
            self.split_side = None
            return path
        side = None
        if cue in ('red', 'orange') and (not use_marks or now - self.cross_time > self.ttl):
            self.direction = cue + '_approach'
            side = 0
        elif cue == 'yellow':
            self.direction = (self.last_marker + '_to_yellow' if use_marks and
                              self.last_marker in ('orange','red') else 'yellow_exit')
            if visible != 'yellow':
                side = 1
        # Scanning two bands away from an approach has no steering benefit. Keep a pair already
        # visible across a brief marker dropout, but always trace it again in the current frame.
        while self.branches and now - self.branches[0][0] > .5:
            self.branches.popleft()
        previous = self.branches[-1] if self.branches and self.mode != 'current' else None
        if side is None and (not previous or now - previous[0] > .14 or cue == 'yellow'):
            self.split_side = None
            return path
        pairs = fork_rows(bgr, mask, path)
        if not pairs:
            self.split_side = None
            return path
        route = self.direction if side is not None and use_marks else None
        if side is None:
            row, left, right = min(pairs, key=lambda r: abs(r[0] - previous[1]))
            if abs(row - previous[1]) > 10 or min(abs(left-previous[2]),abs(right-previous[2])) > 15:
                self.split_side = None
                return path
            side = int(abs(right-previous[2]) < abs(left-previous[2]))
            route = previous[5]
        selected, alt = branch_path(path, pairs, side, self.trace_bottom)
        self.fork_route = route if alt else None
        if self.crossing is not None and side==0 and alt:
            self.crossing.remember(alt,now)
        self.alternatives = alt
        self.split_side = side if alt else None
        if alt and self.mode != 'current':
            row, left, right = min(alt, key=lambda r: abs(r[0] - 156))
            self.branches.append((now, row, (left,right)[side], left, right, route))
        return selected

    def update(self, now, edge, tangent, near_x, middle_x, far_x, continuous):
        if not continuous or self.mode == 'current':
            self.history.clear()
        while self.history and now - self.history[0][0] > .5:
            self.history.popleft()
        self.history.append((now, edge, tangent, near_x, middle_x, far_x))
        start = next((v for v in self.history if now-v[0] <= .24),self.history[-1])
        span = now-start[0]
        self.edge_velocity = bound((edge-start[1])/span,-2.,2.) if span>=.08 else 0.
        sign = 1. if tangent >= 0 else -1.
        recent = [v for v in self.history if now - v[0] <= .30]
        stable = (len(recent) >= 3 and now - recent[0][0] >= .09 and
                  sum(sign * v[2] > .035 for v in recent) >= .8 * len(recent))
        if self.alternatives:
            self.segment = 'fork_entry' if self.split_side == 0 else 'rejoin'
            if len(self.branches)>=2:
                last=self.branches[-1]
                first=next((v for v in self.branches if abs(v[1]-last[1])<=5),last)
                width_change=(last[4]-last[3])-(first[4]-first[3])
                if last[0]-first[0] >= .09 and abs(width_change)>5.:
                    self.segment='fork_entry' if width_change>0. else 'rejoin'
        elif self.direction == 'yellow_exit' or self.direction.endswith('_to_yellow'):
            self.segment = 'crossing_exit'
        elif near_x is not None and far_x is not None and abs(near_x - far_x) > 25:
            self.segment = 'corner_entry'
        elif len(self.history) >= 3 and abs(self.history[0][2]) > abs(tangent) + .15:
            self.segment = 'corner_exit'
        else:
            self.segment = 'straight' if near_x is not None and middle_x is not None else 'unknown'
        return stable

    def pursuit(self, path, speed, previous, gain, lead):
        """Near visible ink in chassis coordinates, advanced by one short drive-response interval."""
        if not self.ground:
            return None
        left, right = previous if previous is not None else (speed,speed)
        travel = lead * .25 * .5 * (left+right)
        rotation = lead * .25 * (right-left) / .20
        c, s = math.cos(rotation), math.sin(rotation)
        values=[]
        for x,y in path:
            lut=self.ground.get(y)
            if lut is None:
                continue
            forward,lateral=lut[int(bound(round(2.*x),0,446))]
            forward-=travel
            f=forward*c+lateral*s
            l=lateral*c-forward*s
            if f>.05:
                values.append(.20*l/(f*f+l*l))
            if len(values)==3:
                break
        if not values:
            return None
        return bound(gain*sum(values)/len(values),-1.,1.)
