"""Score the printed rectangle on manually marked physical camera frames."""
from collections import Counter
import numpy as np


class YellowReview:
    def __init__(self, labels):
        self.near = {i:(a,b) for i,a,b in labels["near"]}
        self.exit = {i:(y,l,h) for i,y,l,h in labels["exit"]}
        self.upper = {i:(y,l,h) for i,y,l,h in labels["upper"]}
        self.steady = {i for first,last in labels["steady_runs"] for i in range(first,last+1)}
        self.counts = {k:Counter() for k in ("original","replay")}
        self.effort = []
        self.onset = {}
        self.starts = {a for a,b in labels["windows"]}

    def observe(self, frame, controller, pair):
        from mat_drive import row_x
        i = frame["frame"]
        old = frame["track_observation"]
        current = controller.observation
        for mode, obs in (("original", old), ("replay", current)):
            counts = self.counts[mode]
            contact = obs.get("bottom_contact")
            x = contact["x"] if contact else None
            path = obs.get("path") or []
            if i in self.near:
                for tag, value, (lo,hi) in zip(("bottom","row186"),(x,row_x(path,186)),self.near[i]):
                    counts[tag] += int(value is not None and lo<=value<=hi)
            if i in self.exit:
                y,lo,hi = self.exit[i]
                at = row_x(path,y)
                counts["after_crossing"] += int(at is not None and lo<=at<=hi)
            if i in self.upper:
                y,lo,hi = self.upper[i]
                at = row_x(path,y)
                counts["upper_only"] += int(x is None and at is not None and lo<=at<=hi)
            if i in self.starts:
                pwm = frame["command_pwm"] if mode=="original" else pair or (0.,0.)
                self.onset.setdefault(i,{})[mode] = dict(x=x,pwm=list(pwm))
        if i in self.steady:
            contact = old["bottom_contact"]
            side = np.sign(111.5-contact["x"])/frame["slider_pwm"]
            before = frame["command_pwm"]
            after = pair or (0.,0.)
            self.effort.append([(before[1]-before[0])*side, (after[1]-after[0])*side])

    def result(self):
        if len(self.effort)!=len(self.steady) or self.onset.keys()!=self.starts:
            raise ValueError("Missing labeled field frames")
        return dict(near_frames=len(self.near),exit_frames=len(self.exit),no_bottom_frames=len(self.upper),
                    scores=self.counts,entry=self.onset,steady_frames=len(self.steady),
                    steady_signed_differential_median=np.median(self.effort,axis=0).tolist())
