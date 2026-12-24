"""Fit the planar camera's appearance with registered real photos. Preserve the motion parameters as priors."""
import argparse
import math
from pathlib import Path
import sys
import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import least_squares
from field_recordings import ROOT, load, save, sha
sys.path.insert(0, str(ROOT / "virtual_track"))
from field_twin import initial_profile, MatCamera


def pinned_view(twin, file, view):
    x, y, h = view
    c, s = math.cos(h), math.sin(h)
    f = twin.camera["forward_offset_m"]
    l = twin.camera["lateral_offset_m"]
    pose = (x - c * f + s * l, y - s * f - c * l, h)
    simulated, labels = twin.render(pose)
    real = np.array(Image.open(ROOT / file).convert("RGB"))
    on_mat = cv2.erode(twin.on_mat.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    return real, simulated, labels, on_mat, pose


def optical_prior(audit, timing_path, out):
    cfg = initial_profile()
    twin = MatCamera(cfg)
    root = ROOT / "virtual_track/calibration"
    views = load(root / "pose_fit_v2.json")["views"]
    other = load(root / "heldout_pose_check_v2.json")
    inputs = [(v["file"], v["camera_xy_yaw"]) for v in views] + [(other["image"], other["fits"]["new"]["camera_xy_yaw"])]
    samples = [pinned_view(twin, path, v) for path, v in inputs]
    rng = np.random.default_rng(241124)
    real = []
    sim = []
    for target, image, label, mat, _ in samples[:-1]:
        for selection in ((label == 1) | (label == 2), (label == 0) & (image.max(2) - image.min(2) > 28),
                          (label == 0) & (image.max(2) - image.min(2) <= 28)):
            valid = cv2.erode((selection & mat).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
            iy, ix = np.where(valid)
            if len(ix):
                pick = rng.choice(len(ix), min(1500, len(ix)), replace=False)
                real.extend(target[iy[pick], ix[pick]])
                sim.extend(image[iy[pick], ix[pick]])
    X = np.array(sim, dtype=float)
    y = np.array(real, dtype=float)
    for k in range(3):
        fit = least_squares(lambda p: p[0] * X[:, k] + p[1] - y[:, k], [1., 0.], bounds=([.15, -120.], [2.5, 120.]), loss="huber", f_scale=10.)
        cfg["appearance"]["gain_rgb"][k] = float(fit.x[0])
        cfg["appearance"]["black_rgb"][k] = float(fit.x[1])
    cfg.update(status="appearance_and_timing_only", source="registered_static_photos_and_field_logs")
    audited = load(audit)["runs"]
    table = load(timing_path)["runs"]
    diag = load(audit)["reviewed_run"]
    # Use the other same-controller run. The previously diagnosed S-junction remains a regression case.
    sources = [v for v in audited if v["controller"] == "smooth" and v["run_id"] != diag and v["run_id"] in table]
    cfg["timing_pairs"] = [pair for r in sources for pair in table[r["run_id"]]]
    cfg["evidence"] = {"fit_photos": [{"path": name, "sha256": sha(ROOT / name)} for name, _ in inputs[:-1]],
                     "timing_logs": [v["log_sha256"] for v in sources]}
    fitted = MatCamera(cfg)
    results = []
    montage = Image.new("RGB", (3 * 224, 3 * 251), "#fafaf7")
    pen = ImageDraw.Draw(montage)
    for i, ((real, before, labels, mat, pose), (path, _)) in enumerate(zip(samples, inputs)):
        after = fitted.render(pose)[0]
        delta = lambda x: float(np.abs(x.astype(float) - real.astype(float))[mat].mean())
        results.append(dict(image=path, role="fit" if i < len(inputs) - 1 else "appearance_holdout", on_mat_pixels=int(mat.sum()),
                            before_mae_dn=delta(before), after_mae_dn=delta(after)))
        for j, (name, im) in enumerate((("real", real), ("before", before), ("fitted", after))):
            montage.paste(Image.fromarray(im), (224 * j, 251 * i + 22))
            pen.text((224 * j + 5, 251 * i + 2), name + "   " + results[-1]["role"], fill="#203530")
    save(out / "appearance_timing_prior.json", cfg)
    save(out / "appearance_comparison.json", dict(views=results,
         timing_samples=len(cfg["timing_pairs"]), metric_motion_heldout=False))
    montage.save(out / "registered_camera_comparison.jpg", quality=92)
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("audit", "timing", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    print(optical_prior(a.audit, a.timing, a.out))
