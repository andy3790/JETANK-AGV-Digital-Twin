# SPDX-License-Identifier: GPL-3.0-or-later
"""Generate independent original-mat RGB for image-only outer-branch steering and S-exit recovery."""
import argparse
import math
import sys
from pathlib import Path
import json
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from round4_camera import ROOT, SceneCamera, create_layout, optical_settings
from yellow_scenarios import PathArc, routes, arc_for_direction
sys.path.insert(0, str(ROOT / 'team_tools'))
from yellow_teacher import Teacher
from camera_effects import write_jpeg


def sample_poses(layout, guides, rng, n):
    outer, branch = routes(layout)
    for i in range(n):
        rev = i // 4 % 2
        sign = 1 - 2 * rev
        guide = PathArc(guides['rev' if rev else 'fwd'], True)
        teacher = Teacher(guide.p)
        start, end, bs = arc_for_direction(outer, branch, sign)
        kind = i % 12
        if kind < 7:
            t = rng.uniform(0, guide.length)
            if kind in (1, 4, 6):
                t0 = guide.nearest(outer.at(start if kind == 1 else end))[0]
                t = t0 + rng.uniform(-0.31, 0.24)
            p = guide.at(t)
            tangent = guide.tangent(t, 0.014)
            lat = rng.choice([1.0, 0.35]) * np.clip(rng.normal(0, 0.034), -0.078, 0.078)
            yr = rng.choice([1.0, 0.4]) * np.clip(rng.normal(0, 0.26), -0.74, 0.74)
        else:
            q = rng.uniform(-0.025, 0.32) if kind not in (7, 11) else rng.uniform(0.0, branch.length)
            s = branch.length - q if bs == 1 else q
            p = branch.at(s)
            tangent = branch.tangent(s, 0.025) * bs
            lat = rng.uniform(-0.032, 0.032)
            yr = rng.uniform(-0.43, 0.43)
            if kind == 10:
                # Heading can already have started blending toward the intended outgoing arc.
                tangent = 0.52 * tangent + 0.48 * outer.tangent(end + sign * 0.02) * sign
        yaw = math.atan2(tangent[1], tangent[0]) + yr
        p = p + lat * np.array([-math.sin(yaw), math.cos(yaw)])
        pose = dict(x=float(p[0]), y=float(p[1]), yaw=yaw)
        yield (pose, rev, kind, teacher.observe([[pose['x'], pose['y'], yaw]])[0])


def collect(args, idx, guides):
    seed = 3719000 + idx * 157
    rng = np.random.default_rng(seed)
    cfg, layout = create_layout(seed, 'printed')
    split = 'train' if idx < 40 else 'val' if idx < 45 else 'test'
    out = args.output / ('session_%03d' % idx)
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'frames.npz').is_file():
        return
    if idx % 4 in (1, 3):
        # Perturb only development sensor mounting; registered test poses stay separate.
        for key, spread in (('height_m', 0.005), ('forward_offset_m', 0.01), ('pitch_deg', 2.1)):
            if key in layout['camera']:
                layout['camera'][key] += float(rng.uniform(-spread, spread))
    camera = SceneCamera(cfg, layout, seed)
    opt = optical_settings(seed + 2911)
    poses = []
    dirs = []
    kinds = []
    labels = []
    grids = []
    samples = []
    from geometry import initial_pose_clear
    try:
        for i, (pose, rev, kind, label) in enumerate(sample_poses(layout, guides, rng, args.count)):
            if not initial_pose_clear(pose, camera.obstacles, cfg, layout['camera']):
                continue
            camera.move(pose)
            clean = camera.render()
            condition = 'shadow' if idx % 8 == 7 and i % 3 == 2 else 'normal'
            rgb = camera.sensor(clean, condition, opt, seed + i)
            # Area means preserve subpixel stripe occupancy; the same encoder runs on the Nano.
            grid = rgb.reshape(28, 8, 28, 8, 3).mean((1, 3)).astype(np.float16)
            poses.append([pose['x'], pose['y'], pose['yaw']])
            dirs.append(rev)
            kinds.append(kind)
            labels.append(label)
            grids.append(grid)
            if i % 12 == 0 or (i % 12 >= 8 and i // 12 % 4 == 0):
                file = 'frame_%04d.jpg' % i
                write_jpeg(out / file, rgb, cfg['jpeg'])
                samples.append([file, len(poses) - 1])
    finally:
        camera.close()
    np.savez_compressed(out/"frames.npz",grid=np.asarray(grids),poses=np.asarray(poses),reverse=np.asarray(dirs),kind=np.asarray(kinds),targets=np.asarray(labels))
    (out/"session.json").write_text(json.dumps(dict(seed=seed,split=split,camera=layout["camera"],samples=samples,count=len(poses)),indent=1))
    print(idx, len(poses), flush=True)


if __name__ == '__main__':
    arg = argparse.ArgumentParser()
    arg.add_argument('guides', type=Path)
    arg.add_argument('output', type=Path)
    arg.add_argument('--first', type=int, required=True)
    arg.add_argument('--last', type=int, required=True)
    arg.add_argument('--count', type=int, default=432)
    args = arg.parse_args(sys.argv[sys.argv.index('--') + 1:])
    with np.load(args.guides) as z:
        guides = {k: z[k] for k in z}
    for idx in range(args.first, args.last):
        collect(args, idx, guides)
