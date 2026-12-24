"""Join verified trial inputs, 1E estimates and optional external per-frame results."""
import json
import math
from pathlib import Path
import re

from ..demo import METHODS, check_key, digest, save_poses, save_report
from ..demo.evaluation import REFERENCE, read_reference
from ._evaluation import evaluate
from ._prepare import CONFIG, TRIALS
from ._tracking import convert, tracking


def _check(path, expected):
    if digest(path) != expected:
        raise ValueError(f"hash mismatch: {path}")


def _rows(path, expected):
    _check(path, expected)
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def _external(results, export, frames, out):
    run = json.loads(results.read_bytes())
    for key in ("manifest_sha256", "settings_sha256"):
        if run[key] != export[key]:
            raise ValueError(f"wrong SLAM input: {key}")
    if run["kind"] not in ("synthetic", "orb_slam3_monocular_fisheye"):
        raise ValueError("unknown result type")
    if not isinstance(run["frames"], list) or not run["frames"]:
        raise ValueError("expected per-frame results, including failures")
    rows = convert(frames, run["frames"])
    runtime = None
    if run["kind"] != "synthetic":
        for key in ("device", "build"):
            if not isinstance(run[key], str) or not run[key].strip():
                raise ValueError(key)
        if not re.fullmatch("[0-9a-fA-F]{64}", run["vocabulary_sha256"]):
            raise ValueError("invalid vocabulary hash")
        for key in ("elapsed_s", "peak_rss_MiB"):
            if type(run[key]) not in (int, float) or not math.isfinite(run[key]) or run[key] <= 0:
                raise ValueError(key)
        runtime = {k: run[k] for k in ("device", "build", "vocabulary_sha256",
                                       "elapsed_s", "peak_rss_MiB")}
        runtime["fps"] = len(rows) / run["elapsed_s"]
    return rows, dict(kind=run["kind"], runtime=runtime, tracking=tracking(rows),
                      results_sha256=digest(results),
                      trajectory_sha256=save_poses(out / "camera.jsonl", rows))


def score(bundle, out, results=None):
    """Only fa78eaa6 can open the reference. Missing ORB results remain null."""
    bundle, out = Path(bundle), Path(out)
    summary = bundle / "summary.json"
    info = json.loads(summary.read_bytes())
    trial = info["trial"]
    session, first, last = TRIALS[trial]
    folder = bundle / "input"
    export = info["export"]
    _check(CONFIG, info["inputs"]["sha256"]["config"])
    _check(folder / "camera.yaml", export["settings_sha256"])
    frames = _rows(folder / "frames.jsonl", export["manifest_sha256"])
    for i, f in zip(range(first, last + 1), frames, strict=True):
        name = f"frames/{i:08d}.png"
        if f["session_key"] != session or f["frame_id"] != i or f["png"] != name:
            raise ValueError("wrong frame sequence")
        _check(folder / name, f["sha256"])
    baseline = {}
    for method in METHODS if session == "fa78eaa6" else ("landmark",):
        rows = _rows(bundle / f"{method}.jsonl", info["pose_sha256"][method])
        for f, row in zip(frames, rows, strict=True):
            check_key(f, row)
        baseline[method] = rows

    out.mkdir(parents=True, exist_ok=False)
    report = dict(trial=trial, bundle_sha256=digest(summary), landmark_runtime=info["landmark_runtime"],
                  tracking={m: tracking(r) for m, r in baseline.items()}, orb=None, position=None)
    orb = None
    if results is not None:
        orb, status = _external(Path(results), export, frames, out)
        base = baseline["landmark"]
        status["valid_in_landmark_gaps"] = sum(r["valid"] and not b["valid"] for r, b in zip(orb, base))
        report["orb"] = status
    if session == "fa78eaa6":
        t, real = read_reference(REFERENCE)
        report["reference_sha256"] = digest(REFERENCE)
        report["position"] = evaluate(t, real, baseline, orb)
    save_report(out, report)
    return report
