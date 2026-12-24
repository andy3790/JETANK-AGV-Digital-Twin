"""Convert live world-to-camera observations, keeping the first map only."""
from collections import Counter
from math import atan2

import numpy as np

from ..demo import check_key, ranges
from ._prepare import camera


def _pose(matrix):
    try:
        tcw = np.asarray(matrix, dtype=float)
    except (TypeError, ValueError):
        return None
    if tcw.shape != (3, 4) or not np.isfinite(tcw).all():
        return None
    rwc = tcw[:, :3].T
    if (not np.allclose(rwc.T @ rwc, np.eye(3), atol=1e-4)
            or not np.isclose(np.linalg.det(rwc), 1., atol=1e-4)):
        return None
    return rwc, -rwc @ tcw[:, 3]


def convert(manifest, observations):
    """Return unscaled planar camera centers and relative body headings, one per input."""
    _, pitch, _ = camera()
    s, c = np.sin(pitch), np.cos(pitch)
    # Camera right/down/forward -> body forward/left/up.
    rbc = np.array([[0., -s, c], [-1., 0., 0.], [0., -c, -s]])
    origin = None
    rows = []
    stream = iter(observations)
    end = object()
    obs = next(stream, end)
    for frame in manifest:
        if rows and (frame["session_key"] != rows[-1]["session_key"]
                     or frame["frame_id"] != rows[-1]["frame_id"] + 1
                     or frame["capture_mono_s"] <= rows[-1]["capture_mono_s"]):
            raise ValueError("unordered manifest")
        row = {k: frame[k] for k in ("session_key", "frame_id", "capture_mono_s")}
        row.update(valid=False, reason="missing_result", camera_x=None, camera_y=None, yaw_rad=None)
        rows.append(row)
        if obs is end:
            continue
        if not isinstance(obs, dict) or type(obs.get("frame_id")) is not int:
            raise ValueError("invalid observation")
        if obs["frame_id"] > frame["frame_id"]:
            continue
        check_key(frame, obs)
        current, obs = obs, next(stream, end)
        state = current["state"]
        if state not in ("NO_IMAGES_YET", "NOT_INITIALIZED", "RECENTLY_LOST", "LOST",
                         "SYSTEM_NOT_READY", "OK_KLT", "OK"):
            raise ValueError(f"unknown tracking state {state}")
        if state != "OK":
            row["reason"] = state
            continue
        epoch = current["map_epoch"]
        if type(epoch) is not int or epoch < 0:
            raise ValueError("missing map identity")
        if origin is not None and epoch != origin[0]:
            row["reason"] = "disconnected_map"
            continue
        pose = _pose(current.get("Tcw"))
        if pose is None:
            row["reason"] = "invalid_Tcw"
            continue
        rwc, center = pose
        if origin is None:
            origin = epoch, rbc @ rwc.T, center
        _, basis, start = origin
        x, y, _ = basis @ (center - start)
        forward = (basis @ rwc @ rbc.T)[:, 0]
        if np.linalg.norm(forward[:2]) < 1e-6:
            row["reason"] = "undefined_yaw"
            continue
        row.update(valid=True, reason="OK", camera_x=float(x), camera_y=float(y),
                   yaw_rad=atan2(forward[1], forward[0]))
    if obs is not end:
        raise ValueError("extra or unordered observation")
    return rows


def tracking(rows):
    segments = ranges(rows, "valid")
    first = next((r for r in segments if r["value"]), None)
    losses = []
    for i, run in enumerate(segments):
        if run["value"] or i == 0:
            continue
        recover = segments[i+1] if i+1 < len(segments) else None
        losses.append(dict(**run, recovered_at=recover and recover["first"],
                           recovery_s=recover and recover["start_s"] - run["start_s"]))
    return dict(n=len(rows), valid=sum(r["valid"] for r in rows),
                first_valid_id=first and first["first"],
                initialization_s=first and first["start_s"] - rows[0]["capture_mono_s"],
                loss_count=len(losses), recoveries=sum(l["recovered_at"] is not None for l in losses),
                losses=losses, invalid_reasons=Counter(r["reason"] for r in rows if not r["valid"]))
