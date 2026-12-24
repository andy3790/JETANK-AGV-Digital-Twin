"""Versioned ego-motion candidates. No scene, depth or route inputs.

The nominal first-order response is a simulation assumption, not hardware
calibration. Each 10ms interval is a constant twist, matching drive_model.
"""
import math
import numpy as np


def enabled(spec):
    return spec.get("motion", {}).get("version") == "twist-response-v1"


def names(spec):
    return [a["id"] for a in spec["motion"]["candidates"]] if enabled(spec) else spec["directions"]


def candidates(spec, state):
    """[v_cmd m/s, omega_cmd rad/s, seconds, v_now, omega_now]."""
    state = np.asarray(state, dtype=np.float32)
    if state.shape != (2,) or not np.isfinite(state).all():
        raise ValueError("Expected finite ego [speed_mps, yaw_rate_rps]")
    values = np.asarray([[a["v"], a["omega"], a["seconds"], *state.tolist()]
                         for a in spec["motion"]["candidates"]], dtype=np.float32)
    validate(values[None], spec)
    return values


def validate(values, spec, batch=None):
    x = np.asarray(values)
    n = len(names(spec))
    if x.ndim != 3 or x.shape[1:] != (n, 5) or (batch is not None and x.shape[0] != batch) or not np.isfinite(x).all():
        raise ValueError("Expected finite motions [B,N,5] matching the contract")
    limits = np.asarray(spec["motion"]["normalization"], float)
    if (abs(x) > limits + 1e-6).any() or (x[:, :, 2] <= 0).any() or (x[:, :, 0] < 0).any():
        raise ValueError("Motion outside the declared operating range")
    if not np.allclose(x[:, :, 3:], x[:, :1, 3:], atol=0, rtol=0):
        raise ValueError("All candidates must share the same current ego state")
    return x


def advance(pose, v, w, dt):
    x, y, yaw = pose
    angle = w * dt
    if abs(w) < 1e-10:
        return np.array([x + v*dt*math.cos(yaw), y + v*dt*math.sin(yaw), yaw + angle])
    return np.array([x + v/w*(math.sin(yaw+angle)-math.sin(yaw)),
                     y - v/w*(math.cos(yaw+angle)-math.cos(yaw)), yaw+angle])


class Trace:
    def __init__(self, values, spec):
        v, w, self.duration, current_v, current_w = map(float, values)
        n = max(1, int(math.ceil(self.duration / .01 - 1e-6)))
        self.dt = self.duration/n
        tau = spec["motion"]["time_constant_s"]
        alpha = 1-math.exp(-self.dt/tau) if tau else 1.
        self.points, self.twists = [np.zeros(3)], []
        for _ in range(n):
            current_v += (v-current_v)*alpha
            current_w += (w-current_w)*alpha
            self.twists.append((current_v, current_w))
            self.points.append(advance(self.points[-1], current_v, current_w, self.dt))
        radius = math.hypot(spec["robot"]["length_m"], spec["robot"]["width_m"])/2
        self.bound = max(abs(a)+radius*abs(b) for a,b in self.twists)*self.duration
        self.count = max(2, int(math.ceil(self.duration/.05)))

    def at(self, fraction):
        seconds = min(1., max(0., fraction))*self.duration
        i = min(int(seconds/self.dt), len(self.twists)-1)
        return advance(self.points[i], *self.twists[i], seconds-i*self.dt)

    def samples(self):
        return np.array([self.at(i/self.count) for i in range(self.count+1)])
