"""Generate recovery steering labels on incoming S poses; only the fitted RGB student ships."""
import json
from pathlib import Path
import sys
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'virtual_track'))
from reference_map import map_layout
from yellow_scenarios import PathArc, arc_for_direction, routes
from yellow_teacher import Teacher


class RecoveryTeacher:
    def __init__(self, guide, direction):
        self.outer = Teacher(guide)
        cfg = json.loads((ROOT / 'virtual_track/config.json').read_text())['track']
        mat = map_layout(cfg['map_side_m'], cfg['path_file'])
        outer, self.branch = routes(dict(reference_map=mat))
        self.target = PathArc(guide, True)
        self.sign = 1 if direction == 'fwd' else -1
        _, end, self.branch_sign = arc_for_direction(outer, self.branch, self.sign)
        t_end = self.target.nearest(outer.at(end))[0]
        b = self.branch
        # Round the nearly perpendicular join with a forward-only, finite-radius arc.
        self.leave = 0.108 if self.branch_sign < 0 else 0.115
        self.join = 0.122 if self.branch_sign < 0 else 0.105
        A = b.at(self.leave if self.branch_sign < 0 else b.length - self.leave)
        T = b.tangent(self.leave if self.branch_sign < 0 else b.length - self.leave, 0.025) * self.branch_sign
        B = self.target.at(t_end + self.join)
        U = self.target.tangent(t_end + self.join, 0.018)
        distance = np.linalg.norm(B - A)
        arm = distance * 0.38
        before = np.linspace(0.45, self.leave, 80)
        after = np.linspace(self.join, self.join + 0.4, 100)
        t = np.linspace(0, 1, 80)[:, None]
        mid = (1 - t) ** 3 * A + 3 * (1 - t) ** 2 * t * (A + T * arm) + 3 * (1 - t) * t * t * (B - U * arm) + t ** 3 * B
        chain = np.vstack((b.at(before if self.branch_sign < 0 else b.length - before)[:-1], mid[:-1], self.target.at(t_end + after)))
        arc = PathArc(chain, False)
        self.merge = PathArc(arc.at(np.linspace(0, arc.length, 220)), False)
        self.source = outer
        self.end = end

    @staticmethod
    def closest(arc, x):
        delta = x[:, None, :2] - arc.a
        t = np.clip((delta * arc.d).sum(-1) / np.maximum(arc.ds ** 2, 1e-12), 0, 1)
        diff = t[:, :, None] * arc.d - delta
        i = np.argmin((diff * diff).sum(2), axis=1)
        j = np.arange(len(x))
        s = arc.cumulative[i] + t[j, i] * arc.ds[i]
        return (s, np.linalg.norm(diff[j, i], axis=1), diff[j, i])

    def labels(self, poses):
        x = np.asarray(poses)
        base = self.outer.observe(x)
        s_b, e_b, _ = self.closest(self.branch, x)
        remaining = s_b if self.branch_sign < 0 else self.branch.length - s_b
        s0, e_o, delta = self.closest(self.target, x)
        s, e_m, d = self.closest(self.merge, x)
        tn = self.merge.tangent(s, 0.018)
        t0 = self.target.tangent(s0, 0.018)
        tb = self.branch.tangent(s_b, 0.025) * self.branch_sign
        heading = np.stack((np.cos(x[:, 2]), np.sin(x[:, 2])), 1)
        # No dependence on whether the sample was originally drawn from the branch or outer path.
        prefer = e_o - e_b + 0.05 * ((heading * tb).sum(1) - (heading * t0).sum(1))
        w = np.clip((prefer - 0.009) / 0.029, 0, 1) * np.clip((0.37 - remaining) / 0.09, 0, 1)
        ahead = (s + 0.011).clip(0, self.merge.length)
        a = self.merge.tangent(ahead - 0.012, 0.018)
        b = self.merge.tangent(ahead + 0.012, 0.018)
        k = np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(1)) / 0.024
        eh = heading[:, 0] * tn[:, 1] - heading[:, 1] * tn[:, 0]
        lat = tn[:, 0] * d[:, 1] - tn[:, 1] * d[:, 0]
        raw = 0.1 * (k + 24 * eh + 225 * lat)
        alt = np.stack((np.clip(raw, -1, 1), eh, lat / 0.075, k * 0.1), axis=1)
        base[:, :4] = (1 - w[:, None]) * base[:, :4] + w[:, None] * alt
        return (base, w)


def relabel(data, guides, planner=None):
    if planner:
        from yellow_merge_planner import Lookup
        lookup = Lookup(planner)
    with np.load(guides) as z:
        teachers = [RecoveryTeacher(z[k], k) for k in ('fwd', 'rev')]
    for f in sorted(data.glob('*/frames.npz')):
        with np.load(f) as z:
            poses = z['poses']
            directions = z['reverse']
        y = np.empty((len(poses), 6), np.float32)
        for i, m in enumerate(teachers):
            mask = directions == i
            selected = poses[mask]
            labels, w = m.labels(selected)
            if planner and i == 0:
                u, cost = lookup.lookup(selected)
                so, eo, _ = m.closest(m.source, selected)
                progress = (so - m.end + m.source.length / 2) % m.source.length - m.source.length / 2
                near_end = np.clip((progress + 0.27) / 0.065, 0, 1) * np.clip((0.235 - progress) / 0.06, 0, 1)
                inside = np.clip((eo - 0.018) / 0.046, 0, 1) * near_end
                amount = np.maximum(w, inside) * np.clip((104.0 - cost) / 24.0, 0, 1)
                labels[:, 0] = labels[:, 0] * (1.0 - amount) + u * amount
                w = np.maximum(w, inside)
            if planner:
                labels[:, 4] = w
            y[mask] = labels
        np.save(f.with_name('planned_targets.npy' if planner else 'merge_targets.npy'), y)


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('data', type=Path)
    p.add_argument('guides', type=Path)
    p.add_argument('--planner', type=Path)
    a = p.parse_args()
    relabel(a.data, a.guides, a.planner)
