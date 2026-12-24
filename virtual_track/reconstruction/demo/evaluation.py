"""Scoring only. No reference positions, timestamps or rates enter 1C."""

from collections import Counter
import csv
import os
from itertools import groupby
from pathlib import Path

import numpy as np

from ..replay import Session
from . import METHODS, TRACK, digest, inputs, predict, save_poses, save_report

REFERENCE = Path(os.environ.get("JETANK_EVAL_REFERENCE") or TRACK / "calibration/field_v3/endpoint_0618.csv")
SHIFTS = tuple(i * 0.085 for i in range(-4, 5))
# Separate repeat with a new origin before the comparison, including sync margin.
CLIP_FIRST_ID = 1728


def read_reference(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    t = np.array([float(r["log_mono_s"]) for r in rows])
    if not len(t) or not np.isfinite(t).all() or not (np.diff(t) > 0).all():
        raise ValueError("invalid reference clock")
    real = np.full((len(t), 3), np.nan)
    for i, row in enumerate(rows):
        if row["tracked"] == "1":
            xyz = [float(row[k] or "nan") for k in ("real_x_W", "real_y_W", "real_yaw_rad")]
            if np.isfinite(xyz).all():
                real[i] = xyz
    return t, real


def interpolate(rows, query):
    """Sample only contiguous, valid 1C segments. No extrapolation."""
    t = np.array([r["capture_mono_s"] for r in rows], dtype=float)
    if not len(t) or not np.isfinite(t).all() or not (np.diff(t) > 0).all():
        raise ValueError("invalid pose clock")
    frames = np.array([r["frame_id"] for r in rows])
    values = np.array([[r[k] for k in ("x_W", "y_W", "yaw_rad")] for r in rows], float)
    ok = np.array([r["valid"] for r in rows], bool) & np.isfinite(values).all(axis=1)
    breaks = (~ok[1:] | ~ok[:-1] | (np.diff(frames) != 1) | (np.diff(t) > 0.160))
    result = np.full((len(query), 3), np.nan)
    for indices in np.split(np.arange(len(rows)), np.flatnonzero(breaks) + 1):
        if not ok[indices[0]]:
            continue
        times = t[indices]
        inside = (query >= times[0]) & (query <= times[-1])
        if not inside.any():
            continue
        segment = values[indices]
        segment[:, 2] = np.unwrap(segment[:, 2])
        for j in range(3):
            result[inside, j] = np.interp(query[inside], times, segment[:, j])
    return result


def errors(real, predicted, mask):
    """A single rigid start alignment for the entire mask, including after gaps."""
    obs, est = real[mask], predicted[mask]
    if not len(obs):
        return np.empty((0, 2))
    angle = obs[0, 2] - est[0, 2]
    c, s = np.cos(angle), np.sin(angle)
    xy = (est[:, :2] - est[0, :2]) @ np.array([[c, s], [-s, c]])
    distance = np.linalg.norm(xy - (obs[:, :2] - obs[0, :2]), axis=1)
    delta = est[:, 2] + angle - obs[:, 2]
    heading = np.abs(np.arctan2(np.sin(delta), np.cos(delta)))
    return np.column_stack((distance, heading))


def spans(t, mask):
    runs = []
    for valid, indices in groupby(range(len(t)), key=lambda i: bool(mask[i])):
        ids = list(indices)
        runs.append(dict(valid=valid, first=ids[0], last=ids[-1], n=len(ids),
                         start_log_s=float(t[ids[0]]), end_log_s=float(t[ids[-1]])))
    return runs


def metrics(t, real, predicted, mask):
    data = errors(real, predicted, mask)
    runs = spans(t, mask)
    gaps = [r for r in runs if not r["valid"]]
    result = dict(n=len(data), missing=len(t)-len(data), gaps=len(gaps),
                  max_gap_samples=max((r["n"] for r in gaps), default=0),
                  start_log_s=float(t[mask][0]) if len(data) else None,
                  end_log_s=float(t[mask][-1]) if len(data) else None,
                  reaches_end=bool(mask[-1]))
    for key, col in zip(("W", "rad"), data.T):
        result["mean_" + key] = float(col.mean()) if len(data) else None
        result["p95_" + key] = float(np.percentile(col, 95)) if len(data) else None
        result["last_" + key] = float(col[-1]) if len(data) else None
    return result, runs, data


def compare(t, real, estimates, table, samples):
    tracked = np.isfinite(real).all(axis=1)
    predictions = {shift: {m: interpolate(rows, t + shift) for m, rows in estimates.items()}
                   for shift in SHIFTS}
    masks = {shift: {m: tracked & np.isfinite(p).all(axis=1) for m, p in by_method.items()}
             for shift, by_method in predictions.items()}
    fixed = {m: np.logical_and.reduce([v[m] for v in masks.values()]) for m in estimates}
    fixed_common = np.logical_and.reduce(list(fixed.values()))
    nominal = {}
    for shift, by_method in predictions.items():
        common = np.logical_and.reduce(list(masks[shift].values()))
        for m, values in by_method.items():
            scopes = {"common": common, "method": masks[shift][m],
                      "fixed_common": fixed_common, "fixed_method": fixed[m]}
            for scope, mask in scopes.items():
                stats, runs, data = metrics(t, real, values, mask)
                record = dict(offset_s=shift, scope=scope, method=m, **stats)
                if table.tell() == 0:
                    csv.writer(table).writerow(record.keys())
                csv.writer(table).writerow(record.values())
                if shift == 0 and scope in ("method", "common"):
                    nominal.setdefault(scope, {})[m] = dict(**stats, spans=runs)
                    for stamp, (distance, heading) in zip(t[mask], data):
                        samples.writerow([scope, m, stamp, distance, heading])
    return nominal


def evaluate(root, out):
    """Compare continuous session playback and a separately initialized clip."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    session = Session("fa78eaa6", root=root)
    report = dict(kind="recorded_overhead_comparison", session=session.key, inputs=inputs(session),
                  trials={})
    for trial, first_id in (("session", 1), ("clip", CLIP_FIRST_ID)):
        frames = (f for f in session.iter_frames() if f["frame_id"] >= first_id)
        rows = predict(session, frames, METHODS)
        summary = {}
        for m, poses in rows.items():
            if [p["frame_id"] for p in poses] != list(range(first_id, 2241)):
                raise ValueError("unexpected fa78eaa6 frame sequence")
            path = out / f"{trial}-{m}.jsonl"
            loss = next((p for p in poses if p["reason"].endswith("_timeout")), None)
            summary[m] = dict(sha256=save_poses(path, poses), first_id=first_id,
                              start_s=poses[0]["capture_mono_s"],
                              first_timeout=loss and loss["frame_id"],
                              sources=Counter(p["source"] for p in poses),
                              invalid_reasons=Counter(p["reason"] for p in poses if not p["valid"]))
        report["trials"][trial] = dict(poses=summary, estimates=rows)

    t, real = read_reference(REFERENCE)
    report.update(reference_sha256=digest(REFERENCE), reference_samples=len(t),
                  reference_spans=spans(t, np.isfinite(real).all(axis=1)))
    for trial, result in report["trials"].items():
        table = out / f"{trial}-errors.csv"
        samples = out / f"{trial}-samples.csv"
        with table.open("x", newline="", encoding="utf-8") as stream, \
                samples.open("x", newline="", encoding="utf-8") as points:
            writer = csv.writer(points)
            writer.writerow(["scope", "method", "log_mono_s", "error_W", "error_rad"])
            result["nominal"] = compare(t, real, result.pop("estimates"), stream, writer)
        result.update(errors_sha256=digest(table), samples_sha256=digest(samples))
    save_report(out, report)
    return report
