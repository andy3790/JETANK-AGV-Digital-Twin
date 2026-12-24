"""Project the intended outer branch for each development pose, with session-specific optics."""
import argparse
import json
import math
from pathlib import Path
import sys
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'virtual_track'), str(ROOT / 'mobilenetv2_tools')]
from center_oracle import OracleImageRows
from reference_map import map_layout


def label_folder(folder):
    cfg = json.loads((ROOT / 'virtual_track/config.json').read_text())
    info = json.loads((folder / 'session.json').read_text())
    cam = info['camera']
    s = math.sin(math.radians(cam['pitch_down_deg']))
    c = math.cos(math.radians(cam['pitch_down_deg']))
    f = np.hypot(cam['capture_width'], cam['capture_height']) / 2 / math.radians(cam['diagonal_fov_deg'] * 0.5)
    model=dict(width=224,height=224,fx=224*f/cam["capture_width"],fy=224*f/cam["capture_height"],cx=112.,cy=112.,
        distortion=cam["fisheye_coefficients"],body_from_camera_opencv=[[0,-s,c,cam["forward_offset_m"]],[-1,0,0,cam["lateral_offset_m"]],[0,-c,-s,cam["height_m"]],[0,0,0,1]])
    route = map_layout(cfg['track']['map_side_m'], cfg['track']['path_file'])['outer_points']
    oracle = OracleImageRows(dict(model=model, route=route))
    attrs = []
    with np.load(folder / 'frames.npz') as data:
        for x, y, h in data['poses']:
            xy, v, _ = oracle.observe(dict(x=x, y=y, yaw=h))
            attrs.append(np.where(v > 0, xy[:, 0], -1))
    arr = np.array(attrs, dtype=np.float32)
    np.save(folder / 'outer_rows.npy', arr)
    return len(arr)


if __name__ == '__main__':
    from concurrent.futures import ProcessPoolExecutor
    p = argparse.ArgumentParser()
    p.add_argument('data', type=Path)
    p.add_argument('--workers', type=int, default=4)
    a = p.parse_args()
    folders = [f.parent for f in sorted(a.data.glob('*/session.json')) if not f.with_name('outer_rows.npy').exists()]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        print('Labelled', sum(pool.map(label_folder, folders)), flush=True)
