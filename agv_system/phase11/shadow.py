"""Shared PC / Python 3.6 observer. No device, policy or movement permissions."""
from collections import Counter
from math import isfinite

import numpy as np

from agv_system.areas.observer import AreaObserver
from agv_system.missions.junction import competing_lines


def checked(value, shape):
    if not isinstance(value, np.ndarray) or value.shape != shape or not np.isfinite(value).all():
        raise ValueError("unexpected model tensor: expected {}".format(shape))
    return value


class Scorer:
    """V6 after visual FC128. Motion is always a named counterfactual, never PWM."""

    def __init__(self, path):
        with np.load(str(path), allow_pickle=False) as pack:
            self.names = tuple(pack["names"].tolist())
            self.actions = checked(pack["actions"], (16, 3))
            self.norm = checked(pack["norm"], (5,))
            self.w1 = checked(pack["w1"], (133, 64))
            self.b1 = checked(pack["b1"], (64,))
            self.w2 = checked(pack["w2"], (64, 3))
            self.b2 = checked(pack["b2"], (3,))
            self.limits = checked(pack["limits"], (3,))
        if (len(set(self.names)) != 16 or len(self.names) != 16 or (self.norm <= 0).any()
                or (self.actions[:, 0] < 0).any() or (self.actions[:, 2] <= 0).any()
                or (np.abs(self.actions) > self.norm[:3]).any()
                or not np.allclose(self.limits, [.8, .1, .1], rtol=0, atol=1e-7)):
            raise ValueError("invalid V6 contract")

    def motions(self, hypothesis):
        speed, yaw = hypothesis
        if not (all(type(x) in (int, float) and isfinite(x) for x in hypothesis)
                and 0 <= speed <= .25 and abs(yaw) <= 2.5):
            raise ValueError("explicit test motion required")
        x = np.empty((16, 5), np.float32)
        x[:, :3] = self.actions
        x[:, 3:] = speed, yaw
        return x

    def logits(self, features, hypothesis):
        x = np.empty((16, 133), np.float32)
        x[:, :128] = checked(features, (1, 128))
        x[:, 128:] = self.motions(hypothesis) / self.norm
        hidden = np.maximum(x @ self.w1 + self.b1, 0)
        return checked(hidden @ self.w2 + self.b2, (16, 3))

    def states(self, logits):
        values = checked(logits, (16, 3)).astype(np.float64)
        exps = np.exp(values - values.max(axis=1, keepdims=True))
        prob = exps / exps.sum(axis=1, keepdims=True)
        a, b, c = self.limits
        clear = (prob[:, 0] >= a) & (prob[:, 1] <= b) & (prob[:, 2] <= c)
        return np.where(clear, "clear", np.where(prob.argmax(1) == 1, "blocked", "unknown"))


class Observer:
    """Statistics only. A frame scores 16 candidates but cannot authorize any."""

    def __init__(self, scorer, hypothesis):
        scorer.motions(hypothesis)
        self.scorer, self.hypothesis = scorer, hypothesis
        self.area = AreaObserver()
        self.observed = Counter()
        self.colors, self.stops = Counter(), Counter()
        self.states = {name: Counter() for name in scorer.names}

    def observe(self, frame, visual, now_ms):
        if type(now_ms) is not int or not 0 <= now_ms - frame.capture_ms < 200:
            self.observed["stale"] += 1
            self.area = AreaObserver()
            return None
        logits = self.scorer.logits(visual, self.hypothesis)
        states = self.scorer.states(logits)
        areas = self.area.observe(frame)
        competing = competing_lines(frame)
        self.observed.update(dict(fresh=1, area_frames=int(bool(areas.areas)),
                                  stable_frames=int(any(a.stable for a in areas.areas)),
                                  stop_frames=int(bool(areas.stops)), competing_frames=int(competing)))
        self.colors.update(a.color or "ambiguous" for a in areas.areas)
        self.stops.update(s.color for s in areas.stops)
        for name, state in zip(self.scorer.names, states):
            self.states[name][str(state)] += 1
        return logits, states, areas, competing

    def report(self):
        return dict(counts=dict(self.observed), colors=dict(self.colors), stop_colors=dict(self.stops),
                    hypothesis_mps_rps=self.hypothesis, candidates=self.states,
                    measured_motion=None, collision_for_control="UNKNOWN",
                    physical_stop="UNKNOWN", motion_authorized=False, auto_local=False)
