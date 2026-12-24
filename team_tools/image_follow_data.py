"""Build session-disjoint image-space road supervision from the archived mat and RGB simulator."""
import argparse
from io import BytesIO
from pathlib import Path
import json
import tempfile
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image
from field_recordings import ROOT, load, save, sha
from field_dataset import write_sample
from field_optical_prior import pinned_view
from field_twin import MatCamera
from yellow_scenarios import PathArc, arc_for_direction

HOME = ROOT.parent / "pjt8_road_head"
EDGE = HOME / "JETANK_EdgeCorner_2026-11-23"
YELLOW = HOME / "JETANK_YellowJunction_2026-11-24"
PRIOR = HOME / "JETANK_FieldCalibration_2026-11-24/reports/appearance_timing_prior.json"
OUTPUT = HOME / "JETANK_TrackFollow_2026-11-25"


def light(rgb, style, rng):
    y, x = np.ogrid[:224, :224]
    out = rgb.astype(np.float32) * rng.uniform(.83, 1.19) + rng.uniform(-8, 8)
    if style in ("shadow", "combined"):
        angle = rng.uniform(-np.pi, np.pi)
        edge = (x - rng.uniform(30, 198)) * np.cos(angle) + (y - rng.uniform(40, 200)) * np.sin(angle)
        shade = np.clip(.5 + edge / rng.uniform(6, 65), 0, 1)
        out *= (1 - shade * rng.uniform(.24, .54))[:, :, None]
    if style in ("glare", "combined"):
        veil = rng.uniform(.27, .68) * np.exp(-((x-rng.uniform(0,224))**2 + (y-rng.uniform(30,224))**2) / (2*rng.uniform(40,115)**2))
        out += veil[:, :, None] * (255 - out)
    return np.uint8(np.clip(out, 0, 255))


def background(kind, rng):
    base = int(rng.integers(43, 215))
    im = np.full((224,224,3), base, np.uint8)
    if kind == "print":
        cv2.putText(im, "SSAFY", (-15, int(rng.integers(105,202))), cv2.FONT_HERSHEY_DUPLEX, 1.9, (32,38,46), 6, cv2.LINE_AA)
        cv2.circle(im, (int(rng.integers(20,200)),55), 24, (40,68,95), -1)
    if kind == "shadow":
        y, x = np.ogrid[:224, :224]
        strength = np.clip((x * rng.uniform(-.9,.9) + y - 112) / rng.uniform(4,32), 0, 1)
        im = (im * (1 - .61 * strength[:, :, None])).astype(np.uint8)
    return im


def edge_rows(stage, rows):
    folder = EDGE / "data"
    records = [json.loads(line) for line in (folder / "manifest.jsonl").read_text(encoding="utf8").splitlines()]
    with ZipFile(folder / "edge_and_corner_2272.zip") as z:
        for i, row in enumerate(records):
            rgb = np.asarray(Image.open(BytesIO(z.read(row["image"]))).convert("RGB"))
            with np.load(BytesIO(z.read(row["evidence"]))) as geom:
                ink = geom["semantic"] == 1
                mask = np.where(ink, np.where(geom["route"], 1, 2), 0).astype(np.uint8)
            if rgb.max() == rgb.min():
                mask.fill(0)
            write_sample(stage, rows, "old_" + row["session_id"], i, rgb, mask, row["split"], "edge")
            rows[-1].update(source_id=row["id"], condition=row["condition"], pose=row["pose"], reverse=row["reverse"])


def make_data(out):
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    profile = load(PRIOR)
    cam = MatCamera(profile)
    outer = PathArc(cam.layout["outer_points"], True)
    branch = PathArc(cam.layout["branches"][-1], False)
    rows = []
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "dataset"
        stage.mkdir()
        edge_rows(stage, rows)
        for i in range(128):
            seed = 25112500 + i
            rng = np.random.default_rng(seed)
            split = ("val" if i % 8 == 6 else "test" if i % 8 == 7 else "train")
            style = rng.choice(["normal","normal","normal","glare","shadow","combined"])
            for j in range(36):
                reverse = bool(rng.integers(2))
                sign = -1 if reverse else 1
                start, end, bs = arc_for_direction(outer, branch, sign)
                route = outer
                s = rng.uniform(0, route.length)
                direction = sign
                if j % 9 in (3,4):
                    s = (start if j % 9 == 3 else end) + rng.uniform(-.20,.16)
                if j % 9 in (5,6):
                    route, direction = branch, bs
                    remaining = rng.uniform(.0, .26)
                    s = remaining if bs < 0 else branch.length - remaining
                p = route.at(s)
                tang = direction * route.tangent(s, .023)
                spread = 1.0 if j % 3 == 0 else .43
                p = p + rng.uniform(-.063,.063)*spread*np.array([-tang[1],tang[0]])
                yaw = np.arctan2(tang[1],tang[0]) + rng.uniform(-.70,.70)*spread
                pose = [float(p[0]),float(p[1]),float(yaw)]
                rgb, mask = cam.render(pose)
                negative = None
                if j in (16,34,35):
                    negative = ("blank","shadow","print")[(i+j) % 3]
                    rgb = background(negative, rng)
                    mask.fill(0)
                elif j == 25:
                    pose = [float(rng.uniform(.54,.77)), float(rng.uniform(.53,.75)),float(rng.uniform(-.2,.9))]
                    rgb, mask = cam.render(pose)
                    negative = "carpet" if not mask.any() else None
                rgb = light(rgb, style, rng)
                write_sample(stage, rows, "mat_" + str(seed), j, rgb, mask, split, "mat")
                rows[-1].update(seed=seed, condition=str(style), pose=pose, reverse=reverse, negative=negative)
        # Only physically registered interior pixels with matching dark or light evidence are supervised.
        for n, v in enumerate(load(ROOT / "virtual_track/calibration/pose_fit_v2.json")["views"]):
            real, _, label, on_mat, _ = pinned_view(cam, v["file"], v["camera_xy_yaw"])
            gray = cv2.cvtColor(real, cv2.COLOR_RGB2GRAY)
            mask = np.full_like(label,255)
            for cls in (0,1,2):
                inside = cv2.erode(((label==cls)&on_mat).astype(np.uint8),np.ones((7,7),np.uint8)).astype(bool)
                mask[inside & ((gray>125) if cls==0 else (gray<82))] = cls
            write_sample(stage, rows, "registered_photo", n, real, mask, "train", "registered_photo")
            rows[-1]["original"] = v["file"]
        save(stage / "dataset.json", dict(control_space="image", seed_base=25112500, profile_sha256=sha(PRIOR),
             edge_manifest_sha256=sha(EDGE/"data/manifest.jsonl"), incident_used_for_training=False, rows=rows))
        stage.rename(out)
    print("image/mask pairs",len(rows),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUTPUT/"dataset")
    make_data(p.parse_args().out)
