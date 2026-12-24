"""Offline JETANK recording demo. No reference trajectory is needed for playback."""

from collections import Counter
from hashlib import sha256
from itertools import groupby, pairwise, tee
import json
from pathlib import Path
import platform
from time import perf_counter

import cv2
import numpy as np

from .._profile import CAMERA_CONFIG, DRIVE_CONFIG, TRACK
from ..geometry import estimate_pair
from ..pose import estimate_poses
from ..replay import Session
from ..viewer import Viewer


LATEST = {"e70c5bbb": 1164, "f28c3539": 1037, "1c1de966": 48,
          "99dbb124": 1288, "e2bc4744": 433, "a0a1856c": 391}
METHODS = ("pwm", "flow", "fused", "landmark")


def digest(path):
    h = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def inputs(session):
    paths = {key: session.root / session.entry[key] for key in ("log", "frame_archive")}
    paths.update(config=CAMERA_CONFIG, profile=DRIVE_CONFIG)
    return dict(python=platform.python_version(), numpy=np.__version__, opencv=cv2.__version__,
                sha256={k: digest(path) for k, path in paths.items()})


def save_report(out, data):
    path = out / "summary.json"
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(path, digest(path), flush=True)


def check_key(frame, pose):
    if any(frame[k] != pose[k] for k in ("session_key", "frame_id", "capture_mono_s")):
        raise ValueError(f"pose identity mismatch at {frame['frame_id']}")


def predict(session, frames, methods):
    original, *copies = tee(frames, len(methods) + 1)
    streams = [estimate_poses(it, session.iter_motors(), m) for it, m in zip(copies, methods)]
    rows = {m: [] for m in methods}
    for frame, *poses in zip(original, *streams, strict=True):
        for method, pose in zip(methods, poses):
            check_key(frame, pose)
            rows[method].append(pose)
    return rows


def save_poses(path, rows):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    return digest(path)


def ranges(rows, field):
    """Inclusive runs with observed timestamps, never extend the last sample."""
    spans = []
    for value, group in groupby(rows, lambda row: row[field]):
        segment = list(group)
        first, last = segment[0], segment[-1]
        spans.append(dict(value=value, first=first["frame_id"], last=last["frame_id"],
                          n=len(segment), start_s=first["capture_mono_s"],
                          end_s=last["capture_mono_s"]))
    return spans


def verify_trace(viewer, expected, previous, frame, pose):
    """Independently rasterize the saved coordinates on the 1D grid."""
    point = None
    if frame["valid"] and pose["valid"]:
        size = len(expected)
        xy = np.array([pose["y_W"], pose["x_W"]])
        u, v = np.floor(size / 2 - xy * (size / viewer.map_span_W)).astype(int)
        if 0 <= u < size and 0 <= v < size:
            point = (u, v)
            if previous and previous[0] + 1 == frame["frame_id"]:
                cv2.line(expected, previous[1], point, 1, 1)
            else:
                cv2.circle(expected, point, 1, 1, -1)
    if (viewer.status["robot_visible"] != (point is not None)
            or not np.array_equal(expected, viewer.trajectory)):
        raise ValueError(f"trajectory differs at {frame['frame_id']}")
    return (frame["frame_id"], point) if point is not None else None


def snapshot(out, name, image, viewer):
    ok, png = cv2.imencode(".png", image)
    if not ok:
        raise ValueError("PNG encoding failed")
    with (out / name).open("xb") as stream:
        stream.write(png.tobytes())
    return dict(file=name, sha256=sha256(png).hexdigest(),
                bgr_sha256=sha256(image.tobytes()).hexdigest(), status=viewer.status)


def replay(key, root, out, method="landmark"):
    """Write one new offline bundle. All map frames consume the on-disk poses."""
    if key not in LATEST or method not in METHODS:
        raise ValueError("expected a version 12 session and a 1C method")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    session = Session(key, root=root)
    poses = predict(session, session.iter_frames(), [method])[method]
    if len(poses) != LATEST[key]:
        raise ValueError(f"unexpected frame count for {key}")
    path = out / "poses.jsonl"
    pose_hash = save_poses(path, poses)
    estimated = perf_counter()
    viewer = Viewer()
    expected = np.zeros_like(viewer.trajectory)
    previous = None
    shots = [snapshot(out, "empty.png", viewer.render(), viewer)]
    rows = []
    indices = {1: "first", len(poses) // 2: "middle", len(poses): "end"}
    with path.open(encoding="utf-8") as stream:
        pairs = zip(session.iter_frames(), map(json.loads, stream), strict=True)
        for index, (frame, pose) in enumerate(pairs, 1):
            check_key(frame, pose)
            image = viewer.render_step(frame, pose)
            previous = verify_trace(viewer, expected, previous, frame, pose)
            status = viewer.status
            road = frame["valid"] and status["has_path"]
            mapped = status["state"] == "mapped"
            if mapped and not (frame["valid"] and pose["valid"]):
                raise ValueError("map updated on invalid input")
            if index in indices:
                shots.append(snapshot(out, indices[index] + ".png", image, viewer))
            rows.append(dict(frame_id=frame["frame_id"], capture_mono_s=frame["capture_mono_s"],
                             image=frame["valid"], road=road, pose=pose["valid"], mapped=mapped,
                             road_mapped=road and mapped, visible=previous is not None,
                             flow=pose["source"] in ("flow", "fused", "landmark"),
                             track_lost=(frame["raw"].get("track_observation") or {}).get(
                                 "reason") == "track_lost"))
    elapsed = perf_counter() - start
    n = len(rows)
    counts = {k: sum(row[k] for row in rows) for k in
              ("image", "road", "pose", "mapped", "road_mapped", "visible", "flow", "track_lost")}
    report = dict(
        kind="recording_replay", session=key, method=method, frames=n,
        counts=counts, rates={k: v/n for k, v in counts.items()},
        pose_spans=ranges(rows, "pose"), road_spans=ranges(rows, "road"),
        mapped_spans=ranges(rows, "mapped"), road_mapped_spans=ranges(rows, "road_mapped"),
        sources=Counter(p["source"] for p in poses),
        invalid_reasons=Counter(p["reason"] for p in poses if not p["valid"]),
        corrections=[p["frame_id"] for p in poses if p["source"] == "landmark"],
        events=[{k: e[k] for k in ("event", "frame_id", "cause")} for e in session.iter_events()],
        observed_pixels=status["observed_pixels"], grid_fraction=viewer.observed.mean().item(),
        centerline_pixels=int(viewer.centerline.sum()), map_span_W=viewer.map_span_W,
        trace_checks=n, trace_sha256=sha256(expected.tobytes()).hexdigest(),
        estimate_and_save_s=estimated-start, total_s=elapsed, ms_per_frame=1000*elapsed/n,
        screenshots=shots, poses_sha256=pose_hash, inputs=inputs(session))
    save_report(out, report)
    return report


def audit_batch(root, out):
    """Measure 1B availability independently, even past a permanent 1C loss."""
    sessions = {}
    for key, n in LATEST.items():
        path = out / key / "summary.json"
        report = json.loads(path.read_text(encoding="utf-8"))
        session = Session(key, root=root)
        if report["inputs"]["sha256"] != inputs(session)["sha256"]:
            raise ValueError(f"inputs changed for {key}")
        reasons = Counter()
        directions = Counter((r["raw"].get("track_observation") or {}).get("travel_direction")
                             or "absent" for r in session.records if r["kind"] == "frame")
        start = perf_counter()
        for prev, curr in pairwise(session.iter_frames()):
            if not prev["valid"] or not curr["valid"] or curr["frame_id"] != prev["frame_id"] + 1:
                reasons["invalid_pair"] += 1
                continue
            dt = curr["capture_mono_s"] - prev["capture_mono_s"]
            pair = estimate_pair(prev["bgr"], curr["bgr"], dt)
            reasons["accepted" if pair["valid"] else pair["reason"]] += 1
        if sum(reasons.values()) != n - 1:
            raise ValueError(f"unexpected pair count for {key}")
        sessions[key] = dict(summary_sha256=digest(path), frames=n, method=report["method"],
                             rates=report["rates"], pose_spans=report["pose_spans"],
                             replay_s=report["total_s"], travel_direction=directions,
                             pairs=n-1, pair_reasons=reasons, pair_rate=reasons["accepted"]/(n-1),
                             pair_audit_s=perf_counter()-start)
    save_report(out, dict(kind="recording_batch", sessions=sessions))
