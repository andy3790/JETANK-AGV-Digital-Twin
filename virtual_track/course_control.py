"""Camera tape follower for branching roads, using only RGB and v6 candidate scores."""
import math
import numpy as np

from drive_model import velocity_commands
from jetank_ml.common import candidate_names
from jetank_ml.controller import stop
from jetank_ml.motion import validate


def confidence(logits, spec):
    scores = np.asarray(logits, dtype=float)
    if scores.shape != (1, len(candidate_names(spec)), 3) or not np.isfinite(scores).all():
        raise ValueError("Invalid collision output")
    e = np.exp(scores[0]-scores[0].max(axis=1,keepdims=True))
    p = e/e.sum(axis=1,keepdims=True)
    t = spec["thresholds"]
    free = (p[:,0]>=t["clear_min"]) & (p[:,1]<=t["blocked_max"]) & (p[:,2]<=t["unknown_max"])
    return p, free


class ForkFollower:
    def __init__(self, spec, drive, model, camera):
        from camera_effects import project_xy
        self.spec, self.drive = spec, drive
        self.side = self.single = self.missing = 0
        self.residual = 0.
        # Sample multiple cross sections on a flat ground plane. No map distances,
        # obstacle colours, world poses or waypoint labels are available here.
        self.rows = np.arange(.205,.805,.015)
        self.columns = np.arange(-.24,.241,.003)
        angle = math.radians(camera["pitch_down_deg"])
        c, s = math.cos(angle), math.sin(angle)
        h = camera["height_m"]
        grid = []
        for x in self.rows-camera["forward_offset_m"]:
            depth = c*x+s*h
            grid.append([project_xy((camera["lateral_offset_m"]-y)/depth, (c*h-s*x)/depth,model)
                         for y in self.columns])
        uv = np.floor(grid).astype(int)
        self.valid = ((uv >= 0) & (uv < 224)).all(axis=2)
        self.u, self.v = np.moveaxis(uv.clip(0,223),2,0)

    def traces(self, rgb):
        samples = rgb[self.v,self.u,:]
        intensity = samples.max(axis=2)
        # The camera rig casts a shadow near the lower edge, especially on
        # the far side of the course. Adapt contrast per projected scan line.
        floor = np.percentile(intensity,65,axis=1,keepdims=True)
        dark = self.valid & (intensity < np.clip(.68*floor,58,102)) & (np.ptp(samples,axis=2) < 38)
        lines = []
        for row in dark:
            runs = np.flatnonzero(np.diff(np.r_[False,row,False])).reshape(-1,2)
            lines.append([float(self.columns[a:b].mean()) for a,b in runs if 3 <= b-a <= 14])
        return lines

    def target(self, lines, motions, p, free):
        split = next((i for i,ys in enumerate(lines[:9]) if len(ys)==2
                      and .031 < ys[1]-ys[0] < .17 and abs(sum(ys)) < .085), None)
        if split is not None:
            self.single = 0
            if not self.side:
                # Prefer an allowed direction. For comparable confidence use
                # continuity of the visible stripe beyond the split.
                def rank(sign):
                    mask = (motions[:,0] > 0) & (motions[:,1]*sign>0)
                    score = float(np.mean(p[mask,0]))
                    continuity = sum(any(y*sign>.012 for y in ys) for ys in lines[split:])
                    return (bool((free & mask & (motions[:,0]<.10)).any()), score+.015*continuity)
                self.side = max((1,-1),key=rank)
        elif self.side:
            self.single += 1
            if self.single >= 10:
                self.side = 0
        targets = []
        last = 0.
        for i, ys in enumerate(lines[:7]):
            if not ys:
                continue
            if self.side and len(ys)==2 and abs(sum(ys)) < .15:
                y = max(ys) if self.side>0 else min(ys)
            else:
                y = min(ys,key=lambda v: abs(v-last))
            if targets and abs(y-last) > .04:
                continue
            if abs(y) <= .145:
                x = self.rows[i]
                targets.append(2*.08*y/(x*x+y*y))
                last = y
        return float(np.median(targets)) if targets else None

    def choose(self, rgb, logits, motions):
        try:
            a = validate(np.asarray(motions)[None],self.spec,1)[0]
            p, free = confidence(logits,self.spec)
        except (ValueError,TypeError):
            return stop("invalid_output")
        slow = np.isclose(a[:,0],.08)
        if not (slow & free).any():
            return stop("head_blocked" if p[slow,1].mean() >= p[slow,2].mean() else "head_unknown")
        requested = self.target(self.traces(rgb), a, p, free)
        self.missing = self.missing+1 if requested is None else 0
        if self.missing >= 3:
            return stop("road_lost")
        requested = requested or 0.
        # Accumulate sub-candidate corrections instead of indefinitely ignoring
        # a small lateral error. Only issue an actual cleared candidate.
        yaw = requested+self.residual
        indices = np.flatnonzero(slow & free & (abs(a[:,1]-requested) <= .25))
        if not len(indices):
            return stop("no_safe_turn")
        i = int(min(indices,key=lambda k:(abs(a[k,1]-yaw),-p[k,0])))
        v, w = map(float,a[i,:2])
        self.residual = float(np.clip(yaw-w,-.10,.10))
        left,right = velocity_commands(v,w,self.drive)
        return dict(action=candidate_names(self.spec)[i], reason="course_tracking",
                    candidate_index=i, motion=a[i].tolist(), speed_mps=v, yaw_rate_rps=w,
                    target_yaw_rps=requested, branch_hint=self.side, clear_probability=float(p[i,0]),
                    left_pwm=left,right_pwm=right)
