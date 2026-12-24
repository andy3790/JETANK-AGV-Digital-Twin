"""Read-only inputs for the viewer CLI."""

from collections.abc import Mapping
import json
import math

import numpy as np

from ..replay import Session
from ._playback import ReplayController
from ._viewer import Viewer


def _mock_pose(frame, ordinal):
    phase = ordinal * 0.044
    valid = ordinal % 100 not in range(10, 14)
    return dict(session_key=frame["session_key"], frame_id=frame["frame_id"],
                capture_mono_s=frame["capture_mono_s"], source="mock", valid=valid,
                confidence=0.75 if valid else None, reason="ok" if valid else "mock_pose_gap",
                x_W=0.38 * math.sin(phase) if valid else None,
                y_W=0.38 * (1 - math.cos(phase)) if valid else None,
                yaw_rad=phase if valid else None)


def _demo_frames():
    v, u = np.indices((224, 224))
    for index in range(96):
        center = 110 + 14 * np.sin(v / 78 + index / 18)
        grain = (u * 13 + v * 17 + index * 3) % 15
        floor = 137 + v // 5 + grain
        image = np.stack((floor - 15, floor, floor + 9), axis=-1).astype(np.uint8)
        image[np.abs(u - center) < 7 + v / 32] = (24, 22, 20)
        landmark = "blue" if 20 <= index < 26 else None
        if landmark:
            image[(u - 164) ** 2 + (v - 140) ** 2 < 13 ** 2] = (220, 85, 32)
        rows = range(216, 35, -10)
        yield dict(session_key="demo", frame_id=index, capture_mono_s=index / 20,
                   valid=index != 34, reason="mock_image_missing" if index == 34 else None,
                   bgr=image if index != 34 else None,
                   path_px=[[float(center[y, 0]), y] for y in rows], landmark=landmark)


def demo_controller(map_span_W):
    return ReplayController(_demo_frames, lambda f: _mock_pose(f, f["frame_id"]),
                            (i / 20 for i in range(96)),
                            viewer=Viewer(map_span_W=map_span_W, data_label="SYNTHETIC CAMERA"))


def _load_poses(path):
    poses = {}
    with path.open(encoding="utf-8-sig") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                pose = json.loads(line)
                if (not isinstance(pose, Mapping) or not isinstance(pose.get("session_key"), str)
                        or type(pose.get("frame_id")) is not int):
                    raise ValueError("pose needs a session_key and integer frame_id")
                key = (pose["session_key"], pose["frame_id"])
                if key in poses:
                    raise ValueError(f"duplicate pose key {key}")
                poses[key] = pose
            except ValueError as exc:
                raise ValueError(f"{path.name}:{line_no}: {exc}") from exc
    return poses


def recording_controller(session_key, root, pose_file, map_span_W):
    session = Session(session_key, root=root)
    # Same stable capture order as iter_frames, using its public undecoded records.
    records = sorted((row for row in session.records if row["kind"] == "frame"),
                     key=lambda row: (row["capture_mono_s"] is None, row["capture_mono_s"]))
    if pose_file is None:
        ordinals = {row["source_line"]: index for index, row in enumerate(records)}

        def pose_for_frame(frame):
            return _mock_pose(frame, ordinals[frame["source_line"]])
    else:
        poses = _load_poses(pose_file)
        if records and not any(key[0] == session.key for key in poses):
            raise ValueError(f"pose file has no rows for session {session.key}")

        def pose_for_frame(frame):
            return poses.get((frame["session_key"], frame["frame_id"]))

    return ReplayController(session.iter_frames, pose_for_frame,
                            (row["capture_mono_s"] for row in records),
                            viewer=Viewer(map_span_W=map_span_W))
