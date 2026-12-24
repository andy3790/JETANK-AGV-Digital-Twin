"""Causal synthetic replay. No network, Qt or vehicle interface."""
from dataclasses import dataclass
from itertools import tee
import json
import math
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

from agv_system.phase12 import closure
from agv_system.phase12.floor import Floor, MASK, PX, SIZE
from virtual_track.reconstruction.geometry._projection import _body_to_pixels
from virtual_track.reconstruction.pose import estimate_poses
from virtual_track.reconstruction.replay import Session
from .generate import DEFAULT, COUNT, SOURCE, generate

DIRECTIONS = ("ccw", "cw")
RATES = (.5, 1., 2., 4.)


def prepare(root=DEFAULT):
    """Provision only a missing folder. Never adopt a private recording index."""
    root = Path(root)
    if not root.exists():
        generate(root)
    index = json.loads((root / "index.json").read_bytes())
    scene = json.loads((root / "synthetic-scene.json").read_bytes())
    if index.get("source") != SOURCE or scene.get("source") != SOURCE:
        raise ValueError("합성 예제 폴더를 확인하세요.")
    result = {}
    for entry in index["sessions"]:
        key = entry["session_key"]
        if (key not in ("synthetic-ccw", "synthetic-cw") or key in result
                or entry["source"] != SOURCE or entry["run_id"] != key
                or entry["log"] != key+".jsonl" or entry["frame_archive"] != key+".zip"
                or not (root / entry["log"]).is_file()):
            raise ValueError("예제 색인이 일치하지 않습니다.")
        with ZipFile(root / entry["frame_archive"]) as archive:
            meta = json.loads(archive.read("manifest.json"))
            times = [item["capture_mono_s"] for item in meta["frames"]]
            if (meta["source"] != SOURCE or meta["run_id"] != key or len(times) != COUNT+1
                    or times[0] != 0 or not all(math.isfinite(t) for t in times)
                    or not all(a < b for a, b in zip(times, times[1:]))):
                raise ValueError("프레임 시각을 확인하세요.")
        result[key] = times
    if len(result) != 2:
        raise ValueError("양방향 예제가 필요합니다.")
    return result


# Use the same fitted equidistant lens as the generator, on the Phase 12 patch grid.
def projection():
    y, x = np.indices(MASK.shape)
    body = np.column_stack((142-y.ravel(), 82-x.ravel())) / PX
    return _body_to_pixels(body).reshape(*MASK.shape, 2).astype("f")


UV = projection()


def observations(tile):
    # Same support thresholds as Floor.scene, before any display scaling.
    return {key: max(stable, key=lambda z: z["n"])["center"]
            for key, group in tile.zones.items()
            if (stable := [z for z in group if z["n"] >= 3 and cv2.contourArea(z["hull"]) >= 235])}


@dataclass
class Result:
    status: str
    tile: Floor | None = None
    before: float | None = None
    after: float | None = None
    method: str = ""


def finish(samples, direction, colors):
    """Only accept an endpoint refinement if it agrees with the multi-frame fit."""
    info, poses = closure.solve(samples, MASK, PX, direction, colors)
    if poses is None:
        return Result(info["status"])
    method = "구간 정합"
    direct = closure.register((samples[0][-1], MASK), (samples[-1][-1], MASK))
    if (direct["status"] == "closed" and direct["score"] > info["score"]
            and math.dist(direct["offset"], info["offset"]) <= 5
            and abs(direct["degrees"] - info["degrees"]) <= 3):
        raw = np.array([[*p, yaw] for _, _, p, yaw, _ in samples])
        poses = closure.adjust(raw, direct["offset"], direct["degrees"])
        if np.linalg.norm(poses[:, :2] - raw[:, :2], axis=1).max() > .60*PX:
            return Result("excessive")
        method = "구간 + 양 끝 정합"
    corrected = Floor()
    for (seq, _, _, _, patch), pose in zip(samples, poses, strict=True):
        corrected.pos, corrected.theta = pose[:2], closure.wrap(pose[2])
        if not corrected.paint(patch, seq):
            return Result("outside")
    return Result("closed", corrected, info["raw_gap"], math.dist(poses[0,:2], poses[-1,:2]), method)


class Lap:
    """The only time base is the recording. Pausing never ages or skips a packet."""
    def __init__(self, root, direction, index):
        if direction not in DIRECTIONS:
            raise ValueError(direction)
        self.direction = direction
        key = "synthetic-" + direction
        self.times = index[key]
        self.session = Session(key, root=root)
        self.frames = self.session.iter_frames()
        self.motors = self.session.iter_motors()
        self.images, paired = tee(self.frames)
        self.poses = estimate_poses(paired, self.motors, "landmark")
        self.tile = Floor()
        self.frame = -1
        self.camera = None
        self.elapsed = 0.
        self.rate = 1.
        self.playing = False
        self.result = None

    @property
    def ended(self):
        return self.frame == len(self.times)-1

    def close(self):
        self.playing = False
        for stream in (self.poses, self.frames, self.motors):
            stream.close()

    def advance(self, seconds):
        if not self.playing or self.ended:
            return False
        self.elapsed = min(self.times[-1], self.elapsed + max(0, seconds)*self.rate)
        if self.times[self.frame+1] > self.elapsed:
            return False
        # Consume at most one pair per GUI tick. Catch up without dropping frames.
        frame, pose = next(self.images), next(self.poses)
        seq = self.frame+1
        if (frame["frame_id"] != seq or pose["frame_id"] != seq or not frame["valid"]
                or frame["capture_mono_s"] != self.times[seq]
                or not pose["valid"] or pose["confidence"] < .20):
            raise ValueError("영상과 위치 추정이 일치하지 않습니다.")
        self.camera = frame["bgr"]
        patch = cv2.remap(self.camera, UV, None, cv2.INTER_LINEAR)
        # Body +x forward / +y left -> screen +x right / +y down.
        tile = self.tile
        tile.pos = SIZE/2 - PX*np.array([pose["y_W"], pose["x_W"]])
        tile.theta = -pose["yaw_rad"]
        if not tile.paint(patch, seq):
            raise ValueError("관측 범위를 벗어났습니다.")
        tile.samples.append((seq, self.times[seq], tile.pos.copy(), tile.theta, patch))
        self.frame = seq
        if self.ended:
            self.close()
        return True
