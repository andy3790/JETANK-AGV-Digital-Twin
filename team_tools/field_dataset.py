"""Create trajectory-based labelled RGB from a held-out-verified physical calibration and real field runs."""
import argparse
from pathlib import Path
import sys
import tempfile
import cv2
import numpy as np
from PIL import Image
from field_recordings import ROOT, clip_frames, load, records, save, sha
sys.path.insert(0, str(ROOT / "virtual_track"))
from field_twin import MatCamera, approved
from drive_model import integrate
from field_timing import CommandTiming

SPLITS = ("train", "val", "test")


def write_sample(folder, rows, session, n, rgb, mask, split, origin):
    directory = folder / session
    directory.mkdir(exist_ok=True, parents=True)
    name = str(n).zfill(5)
    Image.fromarray(rgb).save(directory / (name + ".jpg"), quality=95)
    Image.fromarray(mask.astype(np.uint8)).save(directory / (name + ".png"))
    rows.append(dict(image=session + "/" + name + ".jpg", mask=session + "/" + name + ".png",
                     session=session, split=split, source=origin, frame=int(n)))


def real_samples(root, manifest, out, rows):
    seen = set()
    by_split = {s: 0 for s in SPLITS}
    for run in manifest["runs"]:
        split = run.get("learning_split")
        if split not in SPLITS:
            continue
        data = records(root / run["log"])
        uid = data[0]["run_id"]
        if uid in seen or (data[0].get("session_split") == "test" and split != "test"):
            raise ValueError("Physical session leakage")
        seen.add(uid)
        by_id = {r["frame"]: r for r in data if r["kind"] == "frame"}
        labels = {}
        for name, label in (("outer_ink", 1), ("branch_ink", 2), ("background", 0)):
            for n, y, lo, hi in run.get(name, []):
                if not (0 <= lo <= hi < 224 and 0 <= y < 224):
                    raise ValueError("Invalid annotated span")
                labels.setdefault(n, []).append((y, lo, hi, label))
        absent = set(run.get("no_track", []))
        for n, rgb in clip_frames(root / run["clips"], uid, by_id):
            if n not in labels and n not in absent:
                continue
            if n in absent and any(r[3] for r in labels.get(n, [])):
                raise ValueError("Visible ink on a frame labelled absent")
            mask = np.full((224, 224), 0 if n in absent else 255, np.uint8)
            for y, lo, hi, label in labels.get(n, []):
                mask[max(0, y - 2):min(224, y + 3), lo:hi + 1] = label
            write_sample(out, rows, "real_" + uid, n, rgb, mask, split, "real")
            by_split[split] += 1
    if min(by_split["train"], by_split["val"]) == 0:
        raise ValueError("Assign independent annotated real train and validation runs")


def synthetic_session(twin, profile, out, rows, seed, split, count):
    rng = np.random.default_rng(seed)
    route = np.array(twin.layout["outer_points"])
    branch = seed % 5 == 0
    path = np.asarray(twin.layout["branches"][-1]) if branch else route
    i = int(rng.integers(3, len(path) - 3))
    direction = rng.choice([-1, 1])
    a = path[i]
    d = direction * (path[i + 1] - path[i - 1])
    yaw = np.arctan2(d[1], d[0])
    offset = rng.uniform(-.045, .045)
    pos = dict(x=a[0] - offset * np.sin(yaw), y=a[1] + offset * np.cos(yaw), yaw=yaw + rng.uniform(-.72, .72))
    if seed % 9 == 0:
        pos.update(x=.64 * profile["mat_side_m"], y=.63 * profile["mat_side_m"], yaw=0.)
    velocity = (0., 0.)
    pairs = np.array(profile["timing_pairs"])
    blink = seed % 7 == 0
    shadow = seed % 4 == 0
    yy, xx = np.mgrid[:224, :224]
    phase = rng.uniform(0, 2 * np.pi)
    rate = rng.uniform(-.5, .5)
    # Sample consecutive control and exposure conditions, including recoveries and sideways views.
    clock = CommandTiming()
    for n in range(count):
        t, latency = pairs[(seed + n) % len(pairs)]
        t = float(np.clip(t, .006, .8))
        rgb, mask = twin.render(tuple(pos[k] for k in ("x", "y", "yaw")), 1 + np.sin(phase + n * .07) * profile["appearance"]["exposure_jitter"],
                             (velocity[1] - velocity[0]) / profile["drive"]["effective_track_separation_m"])
        if shadow:
            shade = np.clip((xx * .7 + yy * .3 - 110 - 55 * np.sin(n * .035 + phase)) / 14., 0, 1)
            rgb = np.rint(rgb * (1 - .43 * shade[..., None])).astype(np.uint8)
        if blink and count // 2 <= n < count // 2 + 3:
            rgb.fill(220)
            mask.fill(0)
        write_sample(out, rows, "sim_" + str(seed), n, rgb, mask, split, "sim")
        turn = np.sin(phase + n * .09) * .65 + rate
        pair = (.39 * (1 - max(0, turn)), .39 * (1 + min(0, turn)))
        # A fresh command takes effect only after the observed control interval.
        clock.submit(clock.time, latency, pair)
        for dt, applied in clock.advance(clock.time + t):
            pos, velocity = integrate(pos, velocity, *applied, dt, profile["drive"])


def generate(profile_path, manifest_path, out, sessions=60, count=40):
    profile = load(profile_path)
    if not approved(profile):
        raise ValueError("Held-out physical calibration is required for training data")
    if out.exists():
        raise FileExistsError(out)
    if sessions < 10 or count < 6:
        raise ValueError("At least ten independent virtual trajectories required")
    manifest = load(manifest_path)
    rows = []
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "data"
        stage.mkdir()
        real_samples(manifest_path.parent, manifest, stage, rows)
        twin = MatCamera(profile)
        for i in range(sessions):
            split = "val" if i % 10 == 8 else "test" if i % 10 == 9 else "train"
            synthetic_session(twin, profile, stage, rows, 24112400 + i, split, count)
        save(stage / "dataset.json", dict(profile_sha256=sha(profile_path), manifest_sha256=sha(manifest_path), rows=rows))
        stage.rename(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("profile", "manifest", "out"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    generate(a.profile, a.manifest, a.out)
