"""Fit camera, response and skid-steer dynamics to independent, synchronized field runs."""
import argparse
import copy
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.optimize import least_squares

from field_phone import interpolate, phone_poses
from field_recordings import ROOT, clip_frames, load, records, save, sha, timed_commands, timing
sys.path.insert(0, str(ROOT / "virtual_track"))
from drive_model import integrate
from field_twin import MatCamera, initial_profile, sensor_rows
from reference_map import map_layout


def replay(segment, drive):
    times, commands, origin = segment["times"], segment["commands"], segment["poses"][0]
    pose = dict(zip(("x", "y", "yaw"), origin))
    vel = (0., 0.)
    state = (0., 0.)
    j = 0
    previous = times[0]
    values = [list(origin)]
    for end in times[1:]:
        while j < len(commands) and commands[j][0] <= end:
            t, left, right = commands[j]
            if t > previous:
                pose, vel = integrate(pose, vel, *state, t - previous, drive)
            previous = max(t, previous)
            state = (left, right)
            j += 1
        if end > previous:
            pose, vel = integrate(pose, vel, *state, end - previous, drive)
        previous = end
        values.append([pose["x"], pose["y"], pose["yaw"]])
    result = np.array(values)
    result[:, 2] = np.unwrap(result[:, 2])
    result[:, 2] += 2 * np.pi * round((origin[2] - result[0, 2]) / (2 * np.pi))
    return result


def extract_segments(rows, times, poses):
    commands = timed_commands(rows, strict=True)
    frames = [r for r in rows if r["kind"] == "frame"]
    segments = []
    group = []
    for r in frames + [{}]:
        name = (r.get("track_observation") or {}).get("maneuver") if r.get("state") == "moving_command" else None
        if group and name != group[0][0]:
            start = group[0][1] - .12
            last = group[-1][1]
            zeros = [t for t, l, h in commands if t >= last - .005 and l == h == 0.]
            if not zeros:
                raise ValueError("No driver stop for a calibration pulse")
            stop = zeros[0]
            end = stop + .55
            group_name = group[0][0]
            group = []
            if start >= times[0] and end <= times[-1]:
                window = [(t, l, h) for t, l, h in commands if start < t < end]
                prior = [(l, h) for t, l, h in commands if t <= start]
                if prior and any(prior[-1]) or any((l or h) for t, l, h in window if t > stop + .002):
                    raise ValueError("Separate calibration pulses by at least one second")
                t = np.unique(np.r_[start, times[(times > start) & (times < end)], stop, end])
                segments.append(dict(kind=group_name, times=t, poses=interpolate(times, poses, t), commands=window, stop=stop))
        if name:
            group.append((name, r["command_sent_mono_s"]))
    return segments


def drive_values(params):
    left, right, vl, vr, span, lag, coast = params
    return dict(motor_deadband=(left + right) / 2, left_deadband=left, right_deadband=right,
                max_track_speed_m_s=vl, left_gain=1., right_gain=vr / vl,
                effective_track_separation_m=span, time_constant_s=lag, coast_time_s=coast)


def fit_drive(segments):
    features = {s["kind"] for s in segments}
    if not {"straight", "left", "right", "sharp_left", "sharp_right", "onset"} <= features:
        raise ValueError("Missing straight, onset, or a left/right calibration maneuver")
    levels = {round(float(max(v[1:])), 2) for s in segments if s["kind"] == "onset" for v in s["commands"] if max(v[1:]) > 0}
    if len(levels) < 3:
        raise ValueError("Record onset using at least three distinct slider values")

    def residual(p):
        drive = drive_values(p)
        all_errors = []
        for segment in segments:
            diff = replay(segment, drive) - segment["poses"]
            # One radian of heading error equals 0.10 m of tip displacement.
            all_errors.extend((diff[::2] * [1., 1., .10]).ravel())
        return all_errors
    lo = [0., 0., .04, .04, .055, .007, .007]
    hi = [.38, .38, 1.8, 1.8, .50, 1., 1.]
    result = least_squares(residual, [.12, .12, .35, .35, .19, .12, .1], bounds=(lo, hi), loss="soft_l1", f_scale=.004, max_nfev=120)
    return drive_values(result.x)


def measured_metrics(segments, drive):
    out = []
    for s in segments:
        real = s["poses"]
        pred = replay(s, drive)
        i = int(np.searchsorted(s["times"], s["stop"]))

        def distance(v):
            return float(np.linalg.norm(v[-1, :2] - v[0, :2]))
        dist = distance(real)
        yaw = real[-1, 2] - real[0, 2]
        out.append(dict(kind=s["kind"], run=s.get("run"), straight_rel=abs(distance(pred) - dist) / max(.005, dist),
                        yaw_rel=float(abs((pred[-1, 2] - pred[0, 2]) - yaw) / max(.05, abs(yaw))),
                        move_m=dist, turn_rad=float(yaw), coast_error_m=abs(distance(real[i:]) - distance(pred[i:])),
                        times_s=(s["times"] - s["times"][0]).tolist(), phone=real.tolist(), sim=pred.tolist()))
    return out


def camera_values(params, base):
    fwd, lat, height, pitch, scale, radial = params
    camera = copy.deepcopy(base)
    camera.update(forward_offset_m=fwd, lateral_offset_m=lat, height_m=height, pitch_down_deg=pitch)
    camera["intrinsics_px"]["fx"] *= scale
    camera["intrinsics_px"]["fy"] *= scale
    camera["fisheye_coefficients"][0] = radial
    return camera


def row_errors(camera, examples, route):
    result = []
    for ex in examples:
        predicted = sensor_rows(camera, ex["pose"], route, [r[0] for r in ex["outer"]])
        for (_, lo, hi), xs in zip(ex["outer"], predicted):
            center = (lo + hi + 1) / 2
            xs = xs[(xs >= 0) & (xs < 224)]
            result.append(float(xs[np.argmin(abs(xs - center))] - center) if len(xs) else 224.)
    return np.array(result)


def fit_appearance(profile, examples):
    twin = MatCamera(dict(profile, appearance=initial_profile()["appearance"]))
    rgb_pairs = []
    edges = []
    relative_exposures = []
    for ex in examples:
        sim, _ = twin.render(ex["pose"])
        real = ex["rgb"]
        brightness = []
        for y, lo, hi in ex["outer"]:
            mid = (lo + hi) // 2
            for x in (mid, lo - 5, hi + 5):
                if 2 <= x <= 221:
                    observed = real[y - 1:y + 2, x - 1:x + 2].mean(axis=(0, 1))
                    rendered = sim[y - 1:y + 2, x - 1:x + 2].mean(axis=(0, 1))
                    rgb_pairs.append([rendered, observed])
                    if x != mid:
                        brightness.append(float(observed.mean()))
            if lo > 5 and hi < 218:
                line = real[y].mean(axis=1)
                dif = np.abs(np.diff(line))
                window = dif[lo - 5:lo + 5]
                if window.max() > 5:
                    edges.append((ex["yaw_rate"], float((window > window.max() * .50).sum()) / 2.355))
        if brightness:
            relative_exposures.append(float(np.median(brightness)))
    p = np.array(rgb_pairs)
    gain = []
    black = []
    for i in range(3):
        x, y = p[:, 0, i], p[:, 1, i]
        fit = least_squares(lambda v: v[0] * x + v[1] - y, [1., 0.], bounds=([.2, -100.], [2.5, 120.]), loss="huber", f_scale=9.)
        gain.append(float(fit.x[0]))
        black.append(float(fit.x[1]))
    if edges:
        speed, width = np.array(edges).T
        fit = least_squares(lambda v: v[0] + v[1] * abs(speed) - width, [.5, .1], bounds=([0., 0.], [4., 8.]), loss="soft_l1", f_scale=.3)
        blur, motion = fit.x
    else:
        blur, motion = 0., 0.
    ev = np.array(relative_exposures)
    return dict(gain_rgb=gain, black_rgb=black, blur_px=float(blur), motion_blur_px=float(motion),
                exposure_jitter=float(np.clip(np.std(ev) / max(1, ev.mean()), 0, .30)) if len(ev) else 0.)


def fit_manifest(manifest, out, prior_path=None, fixture=False):
    meta = load(manifest)
    root = manifest.parent
    expected = "software_fixture" if fixture else "physical_capture"
    if meta["kind"] != expected or not 0 < meta["line_width_m"] < meta["mat_side_m"]:
        raise ValueError("Measured mat scale and physical capture required")
    prior = load(prior_path) if prior_path else initial_profile()
    profile = copy.deepcopy(prior)
    profile.update(mat_side_m=meta["mat_side_m"], line_width_m=meta["line_width_m"], measured_ink=True)
    route = np.array(map_layout(meta["mat_side_m"], "assets/reference_paths.json")["outer_points"])
    groups = {k: {"segments": [], "examples": []} for k in ("fit", "holdout")}
    evidence = []
    ids = set()
    windows = {}
    clock = []
    images = set()
    for run in meta["runs"]:
        path = root / run["log"]
        rows = records(path)
        header = rows[0]
        uid = header["run_id"]
        role = run["role"]
        group = groups[role]
        if bool(header.get("software_fixture")) != fixture:
            raise ValueError("Device and fixture provenance differ")
        if uid in ids or header.get("controller") != "measure":
            raise ValueError("Independent measurement runs required")
        ids.add(uid)
        f, _, timings = timing(rows)
        by_id = {r["frame"]: r for r in f}
        times, pose = phone_poses(run, meta, root, by_id)
        video_sha = sha(root / run["video"])
        window = [p[0] for p in run["sync"]]
        for other in windows.get(video_sha, []):
            if min(window[1], other[1]) > max(window[0], other[0]):
                raise ValueError("Overlapping phone video across measurement runs")
        windows.setdefault(video_sha, []).append(window)
        evidence.append(dict(run_id=uid, role=role, log=sha(path), video=video_sha, clips=sha(root / run["clips"])))
        segs = extract_segments(rows, times, pose)
        for s in segs:
            s["run"] = uid
        group["segments"].extend(segs)
        ink = {}
        for n, y, lo, hi in run["outer_ink"]:
            if not (1 <= y < 223 and 0 <= lo <= hi < 224):
                raise ValueError("Invalid manually reviewed ink interval")
            if lo == 0 or hi == 223:
                continue  # Clipped ink has no observable physical centre.
            ink.setdefault(n, []).append((y, lo, hi))
        for n, rgb in clip_frames(root / run["clips"], uid, by_id):
            if n not in ink:
                continue
            t = by_id[n]["capture_mono_s"]
            pos = interpolate(times, pose, t)
            j = int(np.clip(np.searchsorted(times, t), 1, len(times) - 1))
            omega = (pose[j, 2] - pose[j - 1, 2]) / (times[j] - times[j - 1])
            group["examples"].append(dict(pose=pos, outer=ink[n], rgb=rgb, yaw_rate=float(omega)))
            images.add((uid, n))
        if any((uid, n) not in images for n in ink):
            raise ValueError("An annotated image is missing")
        if role == "fit":
            clock.extend(timings)
    fit = groups["fit"]
    hold = groups["holdout"]
    for g in (fit, hold):
        examples = g["examples"]
        if len(examples) < 4 or len({y for e in examples for y, _, _ in e["outer"]}) < 3:
            raise ValueError("Label at least three image heights across four or more frames per split")
    base = prior["camera"]
    x0 = [meta["lens_forward_m"], meta.get("lens_left_m", 0.), meta["lens_height_m"], base["pitch_down_deg"], 1., 0.]
    lower = np.array(x0) - [.025, .02, .015, 18., .2, .08]
    upper = np.array(x0) + [.025, .02, .015, 18., .2, .08]
    result = least_squares(lambda v: row_errors(camera_values(v, base), fit["examples"], route), x0, bounds=(lower, upper), loss="soft_l1", f_scale=3.)
    profile["camera"] = camera_values(result.x, base)
    profile["drive"] = fit_drive(fit["segments"])
    profile["appearance"] = fit_appearance(profile, fit["examples"])
    before = measured_metrics(hold["segments"], prior["drive"])
    after = measured_metrics(hold["segments"], profile["drive"])
    before_px = float(np.median(abs(row_errors(base, hold["examples"], route))))
    px = float(np.median(abs(row_errors(profile["camera"], hold["examples"], route))))
    width_errors = []
    twin = MatCamera(profile)
    for ex in hold["examples"]:
        _, label = twin.render(ex["pose"])
        for row, left, right in ex["outer"]:
            edges = np.diff(np.r_[False, label[row] == 1, False].astype(np.int8))
            spans = list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))
            if spans:
                lo, hi = min(spans, key=lambda s: abs(s[0] + s[1] - left - right - 1))
                width_errors.append(abs((hi - lo) - (right - left + 1)))
    gates = {"optics": px <= 5}
    for kind in ("straight", "sharp_left", "sharp_right"):
        metric = "straight_rel" if kind == "straight" else "yaw_rel"
        items = [i for i in after if i["kind"] == kind]
        gates[kind] = bool(items) and all(i[metric] <= .15 and (i["move_m"] > .015 if kind == "straight" else abs(i["turn_rad"]) > .13) for i in items)
    coast = [i for i in after if i["kind"] in ("straight", "sharp_left", "sharp_right")]
    gates["coast"] = bool(coast) and max(i["coast_error_m"] for i in coast) <= meta["line_width_m"]
    passed = all(gates.values()) and len(clock) > 0
    profile.update(status=("fixture_pass" if passed else "fixture_failed") if fixture else ("heldout_pass" if passed else "heldout_failed"),
                   source="software_fixture" if fixture else "physical_recordings",
                   evidence=evidence, timing_pairs=clock, heldout=gates)
    profile["drive"]["calibration_status"] = "field_fit"
    profile["camera"]["calibration_status"] = "field_fit"
    save(out / "field_profile.json", profile)
    save(out / "calibration_comparison.json", dict(status=profile["status"], prior_camera_median_px=before_px,
         camera_median_px=px, heldout_width_rows=len(width_errors),
         width_median_error_px=float(np.median(width_errors)) if width_errors else None,
         heldout=gates, before=before, after=after, evidence=evidence))
    return profile


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--prior", type=Path)
    a = p.parse_args()
    p = fit_manifest(a.manifest, a.out, a.prior)
    print(p["status"], p["heldout"])
    raise SystemExit(0 if p["status"] == "heldout_pass" else 2)
