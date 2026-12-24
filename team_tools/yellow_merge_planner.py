"""Offline constrained forward-drive examples for the acute S exit. The planning grid never ships to the robot."""
import argparse
import json
import math
from pathlib import Path
import sys
import numpy as np
import torch
from torch.nn import functional as F
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'virtual_track'), str(ROOT / 'mobilenetv2_tools')]
from reference_map import map_layout
from yellow_scenarios import PathArc, routes, arc_for_direction
from jetank_ml.camera import pixels_to_ground


def field_dist(samples, arc):
    a = torch.tensor(arc.a, dtype=torch.float32, device='cuda')
    d = torch.tensor(arc.d, dtype=torch.float32, device='cuda')
    ds = (d * d).sum(1).clamp_min(1e-12)
    cum = torch.tensor(arc.cumulative[:-1], dtype=torch.float32, device='cuda')
    distances = []
    arcs = []
    angles = []
    for q in samples.reshape(-1, 2).split(2048):
        delta = q[:, None] - a
        t = ((delta * d).sum(2) / ds).clamp(0, 1)
        dist = (delta - t[:, :, None] * d).square().sum(2)
        v, i = dist.min(1)
        distances.append(v.sqrt())
        arcs.append(cum[i] + ds[i].sqrt() * t[torch.arange(len(i), device='cuda'), i])
        angles.append(torch.atan2(d[i, 1], d[i, 0]))
    sh = samples.shape[:-1]
    return [torch.cat(z).reshape(sh) for z in (distances, arcs, angles)]


def build(kit, out):
    with np.load(kit / 'data/teaching_fwd.npz') as z:
        cam = json.loads(str(z['calibration']))['camera']
    mat = map_layout(1.0, 'assets/reference_paths.json')
    o, b = routes(dict(reference_map=mat))
    direction = 1
    _, end, _ = arc_for_direction(o, b, direction)
    x = np.arange(-0.015, 0.5, 0.006)
    y = np.arange(0.035, 0.46, 0.006)
    h = np.arange(-0.17, 4.34, 0.035)
    Z, Y, X = torch.meshgrid(*[torch.tensor(k, dtype=torch.float32, device='cuda') for k in (h, y, x)], indexing='ij')
    XY = torch.stack((X[0], Y[0]), axis=2)
    eo, arc, ang = field_dist(XY, o)
    eb, ba, bang = field_dist(XY, b)
    # Fine ground-plane distance to the physical black stripe at the projected near row.
    resolution = 0.0025
    xl, yl = (-0.64, -0.56)
    gy,gx=torch.meshgrid(torch.arange(yl,.76,resolution,device="cuda"),torch.arange(xl,.79,resolution,device="cuda"),indexing="ij")
    fine = torch.stack((gx, gy), axis=2)
    outer_d = field_dist(fine, o)[0]
    branch_d = field_dist(fine, b)[0]
    ink = torch.minimum(outer_d, branch_d)
    us = np.arange(1.0, 224.0, 2.5)
    ground = pixels_to_ground(np.column_stack((us, np.full(len(us), 200.5))), cam)
    border = torch.full_like(X, -1.0)
    outer_border = border.clone()
    for u, (fwd, left) in zip(us, ground):
        xi = ((X + fwd * torch.cos(Z) - left * torch.sin(Z) - xl) / resolution).round().long().clamp(0, ink.shape[1] - 1)
        yi = ((Y + fwd * torch.sin(Z) + left * torch.cos(Z) - yl) / resolution).round().long().clamp(0, ink.shape[0] - 1)
        margin = float(min(u, 224 - u))
        border = torch.maximum(border, torch.where(ink[yi, xi] < 0.01, margin, -1.0))
        outer_border = torch.maximum(outer_border, torch.where(outer_d[yi, xi] < 0.01, margin, -1.0))
    gate = border >= 1.0
    pos = (arc - end + o.length / 2) % o.length - o.length / 2
    # Arrival needs a forward tangent beyond the junction, close to the intended outer stripe.
    at = (end + 0.065) % o.length
    dst = o.at(at)
    heading = o.tangent(at)
    dx = X - dst[0]
    dy = Y - dst[1]
    dot = math.cos(0) * torch.cos(Z) * heading[0] + torch.sin(Z) * heading[1]
    along = dx * heading[0] + dy * heading[1]
    side = -dx * heading[1] + dy * heading[0]
    road_dot = torch.cos(Z - ang)
    # Once established on the outgoing curve the ordinary outer follower takes over.
    goal = (pos > 0.09) & (pos < 0.235) & (road_dot > 0.87) & (eo < 0.026) & gate
    lo = torch.tensor([x[0], y[0], h[0]], dtype=torch.float32, device='cuda')
    hi = torch.tensor([x[-1], y[-1], h[-1]], dtype=torch.float32, device='cuda')
    actions = np.linspace(-1.0, 1.0, 9)
    step = 0.016
    # Cached successors for a short command. Mid-primitive visibility is checked too.
    grids = []
    costs = []
    common = 1.0 + 1.2 * (torch.minimum(eo, eb) / 0.055).clamp(0, 2).square()
    visibility = 0.7 * ((19.0 - border).clamp(0, 19) / 19).square() + 0.26 * ((9.0 - outer_border).clamp(0, 9) / 9)
    for u in actions:
        k = u * 9.6
        def advance(s):
            angle = Z + k * s
            if abs(k) < 1e-06:
                xx = X + s * torch.cos(Z)
                yy = Y + s * torch.sin(Z)
            else:
                xx = X + (torch.sin(angle) - torch.sin(Z)) / k
                yy = Y + (torch.cos(Z) - torch.cos(angle)) / k
            return 2 * (torch.stack((xx, yy, angle), 3) - lo) / (hi - lo) - 1.0
        g = advance(step)
        m = F.grid_sample(gate.float()[None, None], advance(step * 0.5)[None], mode='bilinear', padding_mode='zeros', align_corners=True)[0, 0]
        valid = g.abs().max(3).values <= 1.0
        grids.append(g)
        route_cost = torch.minimum((pos - 0.065).abs(), torch.tensor(0.3, device='cuda')) / 0.3 * 0.1
        join_cost = 2.7 * torch.clamp((pos + 0.012) / 0.06, 0, 1) * torch.clamp((eo - 0.03) / 0.032, 0, 2)
        costs.append(join_cost+common+visibility+route_cost+.08*abs(u)+2.8*(~gate)+1.5*(1.-m)+torch.where(valid,0.,130.))
    V = torch.where(goal, 0.0, 400.0)
    for iteration in range(105):
        qs=[F.grid_sample(V[None,None],g[None],mode="bilinear",padding_mode="border",align_corners=True)[0,0]+cost for g,cost in zip(grids,costs)]
        Q = torch.stack(qs)
        V = torch.where(goal, 0.0, Q.min(0).values.clamp_max(400.0))
    # Blend near-identical controls to reduce discretization artifacts.
    weights = torch.softmax(-(Q - Q.min(0).values) / 0.11, dim=0)
    u = (weights * torch.tensor(actions, dtype=torch.float32, device='cuda')[:, None, None, None]).sum(0)
    np.savez_compressed(out,x=x,y=y,h=h,value=V.cpu().numpy().astype(np.float16),turn=u.cpu().numpy().astype(np.float16),border=border.cpu().numpy().astype(np.int8))
    print('reachable', (V < 80).sum().item(), 'goals', goal.sum().item(), flush=True)


class Lookup:
    def __init__(self, path):
        with np.load(path) as z:
            self.axes = [z[k] for k in ('x', 'y', 'h')]
            self.A = z['turn'].astype(float)
            self.V = z['value'].astype(float)
    def lookup(self, poses):
        minv = np.array([a[0] for a in self.axes])
        d = np.array([a[1] - a[0] for a in self.axes])
        v = np.array(poses, float).copy()
        v[:, 2] = np.where(v[:, 2] < -0.17, v[:, 2] + 2 * np.pi, v[:, 2])
        q = (v - minv) / d
        shape = np.array([len(a) for a in self.axes])
        inside = ((q >= 0) & (q < shape - 1)).all(1)
        q = np.clip(q, 0, shape - 1.001)
        base = np.floor(q).astype(int)
        phase = q - base
        t = np.zeros(len(v))
        val = np.zeros(len(v))
        for x in (0, 1):
            for y in (0, 1):
                for z in (0, 1):
                    w = (phase[:, 0] if x else 1 - phase[:, 0]) * (phase[:, 1] if y else 1 - phase[:, 1]) * (phase[:, 2] if z else 1 - phase[:, 2])
                    key = (base[:, 2] + z, base[:, 1] + y, base[:, 0] + x)
                    t += w * self.A[key]
                    val += w * self.V[key]
        return (t, np.where(inside, val, 999.0))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('kit', type=Path)
    p.add_argument('output', type=Path)
    a = p.parse_args()
    build(a.kit, a.output)
