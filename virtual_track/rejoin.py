"""PC adapter for the recorded 12_rejoin_priority controller (no hardware imports)."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

PROFILE = "12_rejoin_priority"
DRIVE_SHA256 = "bdb462fdebd5264d018eb8d03512e7ae0ee2ab9336f2ac3f6cf34873f559060d"
FILES = ("mat_drive.py", "mat_context.py", "image_follow.py", "auto_track.py", "road.onnx")


def profile_directory():
    directory = Path(__file__).resolve().parent
    bundled = directory / PROFILE
    if bundled.is_dir():
        return bundled
    return directory.parents[1]/"pjt8_road_head/JETANK_Log_Handoff_2026-11-27/versions"/PROFILE/"runtime"


def verified_profile(root):
    data = (root / "drive.json").read_bytes()
    if hashlib.sha256(data).hexdigest() != DRIVE_SHA256:
        raise ValueError("Unexpected rejoin steering profile")
    profile = json.loads(data)
    for name in FILES:
        expected = profile["model_sha256"] if name == "road.onnx" else profile["files"][name]
        if hashlib.sha256((root/name).read_bytes()).hexdigest() != expected:
            raise ValueError("Unexpected rejoin runtime file: " + name)
    return profile


def silhouettes(bgr):
    """Candidate upright edges, in pixels. A floor patch alone is insufficient."""
    import cv2
    hue, sat, value = cv2.split(cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV))
    masks = [(sat > 85) & (value > 40) & (hue >= lo) & (hue < hi)
             for lo, hi in ((0,21),(21,43),(43,100),(100,145),(145,180))]
    masks.append((value < 58) & (sat < 90))
    result = []
    for mask in masks:
        clean = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5,5),np.uint8))
        labels, ids, boxes, _ = cv2.connectedComponentsWithStats(clean)
        for i in range(1, labels):
            x, y, w, h, area = map(int,boxes[i])
            if y > 33 or w < 12 or h < 35 or y+h < 58 or w > 135 or area < .50*w*h:
                continue
            foot = np.flatnonzero((ids[y+h-8:y+h]==i).any(axis=0))
            if len(foot) >= 6:
                result.append([int(foot[0]), int(foot[-1]), y+h-1])
    return result


class RoadFollower:
    def __init__(self, root, dt):
        import cv2
        import onnxruntime as ort
        profile = verified_profile(root)
        sys.path.insert(0, str(root))
        try:
            from mat_drive import MatDrive
        finally:
            sys.path.pop(0)
        for name in FILES[:-1]:
            module = sys.modules[name[:-3]]
            if Path(module.__file__).resolve() != (root/name).resolve():
                raise RuntimeError("Wrong controller module loaded: " + name)
        cv2.setNumThreads(1)
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = 2
        self.session = ort.InferenceSession(str(root/"road.onnx"), opt, providers=["CPUExecutionProvider"])
        self.controller = MatDrive(profile["steering"])
        self.index = 0
        self.dt = dt
        self.speed = profile["default_pwm"]
        self.info = dict(steering=PROFILE, road_sha256=profile["model_sha256"],
                         drive_sha256=DRIVE_SHA256, road_pwm=self.speed)

    def predict(self, rgb):
        x = (rgb.astype(np.float32)/255.-np.float32([.485,.456,.406]))/np.float32([.229,.224,.225])
        logits, turn = self.session.run(["route_logits","steering"], {"image":x.transpose(2,0,1)[None]})
        if not np.isfinite(logits).all() or not np.isfinite(turn).all():
            raise ValueError("Invalid road prediction")
        p = np.exp(logits[0]-logits[0].max(axis=0))
        ctl = self.controller
        ctl.frame_mask = p/p.sum(axis=0)
        ctl.frame_turn = float(turn.item())
        # Replay in simulation time. Render latency must not break camera history.
        captured = 1. + self.index*self.dt
        self.index += 1
        bgr = np.ascontiguousarray(rgb[:,:,::-1])
        pair, status = ctl.step(bgr, self.speed, captured, captured)
        return dict(pwm=None if pair is None else list(map(float,pair)),
                    silhouettes=silhouettes(bgr), cause=ctl.cause, status=status, turn=ctl.frame_turn,
                    path=[[float(x),float(y)] for x,y in ctl.path],
                    rejoin=(ctl.choice or {}).get("rejoin_state"))
