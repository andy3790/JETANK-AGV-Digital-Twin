"""Create development-only steering labels from the independent camera-taught outer circuit."""
import argparse
import json
import math
from pathlib import Path
from zipfile import ZipFile
import numpy as np

def make_guides(kit, out):
    fields = {}
    with ZipFile(kit / 'trajectories/trials.zip') as trials, np.load(kit / 'steering/original_mat.npz') as z:
        for i, d in enumerate(('fwd', 'rev')):
            manifest = json.loads(trials.read('drive/dev_temporal/normal_0_' + d + '/summary.json'))
            if not manifest['development'] or manifest['oracle']:
                raise ValueError('Independent camera demonstration needed')
            origin = manifest['pose']
            h = origin['yaw']
            axes = np.array([[math.cos(h), math.sin(h)], [-math.sin(h), math.cos(h)]])
            fields[d] = z[str(i) + '_target'] @ axes + [origin['x'], origin['y']]
    np.savez_compressed(out, **fields)


class Teacher:
    def __init__(self, points):
        self.p = points
        self.d = np.roll(points, -1, axis=0) - points
        self.ds = np.linalg.norm(self.d, axis=1)
        self.c = np.r_[0.0, np.cumsum(self.ds)]
        self.length = self.c[-1]
        self.h = np.arctan2(self.d[:, 1], self.d[:, 0])
        angle = np.roll(self.h, -1) - self.h
        self.k = np.arctan2(np.sin(angle), np.cos(angle)) / (0.5 * (self.ds + np.roll(self.ds, -1)))
        self.locations = self.c[:-1] + 0.5 * self.ds

    def observe(self, poses):
        X = np.asarray(poses)
        delta = X[:, None, :2] - self.p
        t = np.clip((delta * self.d).sum(2) / self.ds ** 2, 0, 1)
        diff = t[:, :, None] * self.d - delta
        i = np.argmin((diff * diff).sum(2), axis=1)
        j = np.arange(len(X))
        s = self.c[i] + t[j, i] * self.ds[i]
        h=np.arctan2(np.interp(s,self.locations,np.sin(self.h),period=self.length),np.interp(s,self.locations,np.cos(self.h),period=self.length))
        lateral = diff[j, i, 1] * np.cos(h) - diff[j, i, 0] * np.sin(h)
        heading = np.arctan2(np.sin(h - X[:, 2]), np.cos(h - X[:, 2]))
        k = np.interp(s + 0.011, self.c[1:], self.k, period=self.length)
        turn = np.clip(0.1 * (k + 26 * np.sin(heading) + 240 * lateral), -1, 1)
        return np.stack((turn,np.sin(heading),lateral/.075,k*.10,np.cos(s*2*np.pi/self.length),np.sin(s*2*np.pi/self.length)),axis=1).astype(np.float32)

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('kit', type=Path)
    p.add_argument('output', type=Path)
    a = p.parse_args()
    make_guides(a.kit, a.output)
