"""Create independent SLAM inputs and measure the default 1E pose path."""
import ctypes
from hashlib import sha256
import json
import platform
import sys
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import cv2
import numpy as np

from .._profile import CAMERA_CONFIG as CONFIG
from ..demo import LATEST, METHODS, digest, inputs, predict, save_poses, save_report
from ..demo.evaluation import CLIP_FIRST_ID
from ..replay import Session

TRIALS = {key: (key, 1, n) for key, n in LATEST.items()}
TRIALS.update(session=("fa78eaa6", 1, 2240), clip=("fa78eaa6", CLIP_FIRST_ID, 2240))


def camera():
    cfg = json.loads(CONFIG.read_bytes())
    cam = cfg["camera"]
    fx, fy, cx, cy = cam["intrinsics_px"]
    if (cam["projection"] != "opencv_fisheye" or cam["intrinsics_reference_size"] != [224, 224]
            or cam["fisheye_coefficients"] != [0] * 4 or (cx, cy) != (112, 112)):
        raise ValueError("expected 1B equidistant profile")
    # Candidate settings only. The nominal rate never replaces the capture clock.
    yaml = f"""%YAML:1.0
File.version: "1.0"
Camera.type: "KannalaBrandt8"
Camera1.fx: {fx}
Camera1.fy: {fy}
Camera1.cx: {cx - 0.5}
Camera1.cy: {cy - 0.5}
Camera1.k1: 0.0
Camera1.k2: 0.0
Camera1.k3: 0.0
Camera1.k4: 0.0
Camera.width: 224
Camera.height: 224
Camera.fps: {cam['capture_fps']}
Camera.RGB: 0
ORBextractor.nFeatures: 600
ORBextractor.scaleFactor: 1.2
ORBextractor.nLevels: 5
ORBextractor.iniThFAST: 20
ORBextractor.minThFAST: 7
Viewer.KeyFrameSize: 0.05
Viewer.KeyFrameLineWidth: 1.0
Viewer.GraphLineWidth: 1.0
Viewer.PointSize: 2.0
Viewer.CameraSize: 0.08
Viewer.CameraLineWidth: 3.0
Viewer.ViewpointX: 0.0
Viewer.ViewpointY: -0.7
Viewer.ViewpointZ: -3.5
Viewer.ViewpointF: 500.0
"""
    offset = np.array([cam["forward_offset_m"], cam["lateral_offset_m"]]) / cfg["track"]["map_side_m"]
    return yaml, np.deg2rad(cam["pitch_down_deg"]), offset


def _peak_mib():
    if sys.platform == "win32":
        # PROCESS_MEMORY_COUNTERS: cb, faults, peak working set, seven SIZE_Ts.
        class Counters(ctypes.Structure):
            _fields_ = [("cb", ctypes.c_uint32), ("faults", ctypes.c_uint32),
                        ("sizes", ctypes.c_size_t * 8)]
        data = Counters()
        data.cb = ctypes.sizeof(data)
        handle = ctypes.c_void_p(-1)  # current process
        if not ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(data), data.cb):
            raise ctypes.WinError()
        return data.sizes[0] / 2**20
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**20 if sys.platform == "darwin" else 1024)


def iter_images(folder):
    """Yield (identity, BGR) from an isolated input/ folder in capture order."""
    folder = Path(folder)
    previous = None
    with (folder / "frames.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            identity = {k: row[k] for k in ("session_key", "frame_id", "capture_mono_s")}
            t = identity["capture_mono_s"]
            if not np.isfinite(t) or (previous and (
                    identity["session_key"] != previous["session_key"]
                    or identity["frame_id"] != previous["frame_id"] + 1
                    or t <= previous["capture_mono_s"])):
                raise ValueError("invalid capture order")
            name = f"frames/{identity['frame_id']:08d}.png"
            data = (folder / name).read_bytes()
            if name != row["png"] or sha256(data).hexdigest() != row["sha256"]:
                raise ValueError("wrong image")
            bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
            if bgr is None or bgr.shape != (224, 224, 3) or bgr.dtype != np.uint8:
                raise ValueError("invalid image")
            previous = identity.copy()
            yield identity, bgr


def _export(session, first, last, folder):
    folder.mkdir()
    (folder / "frames").mkdir()
    settings = folder / "camera.yaml"
    settings.write_text(camera()[0], encoding="ascii", newline="\n")
    manifest = folder / "frames.jsonl"
    rows = []
    with ZipFile(session.root / session.entry["frame_archive"]) as archive:
        frames = (f for f in session.iter_frames() if f["frame_id"] >= first)
        for i, frame in zip(range(first, last + 1), frames, strict=True):
            t = frame["capture_mono_s"]
            if (not frame["valid"] or frame["frame_id"] != i or frame["session_key"] != session.key
                    or t is None or not np.isfinite(t) or (rows and t <= rows[-1]["capture_mono_s"])):
                raise ValueError(f"invalid replay frame at {i}")
            name = f"frames/{i:08d}.png"
            path = folder / name
            with path.open("xb") as stream:
                stream.write(archive.read(name))
            bgr = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_UNCHANGED)
            if not np.array_equal(bgr, frame["bgr"]):
                raise ValueError(f"pixel mismatch at {i}")
            rows.append(dict(session_key=session.key, frame_id=i, capture_mono_s=t,
                             png=name, sha256=digest(path)))
    return dict(manifest_sha256=save_poses(manifest, rows), settings_sha256=digest(settings),
                n=len(rows), start_s=rows[0]["capture_mono_s"], end_s=rows[-1]["capture_mono_s"])


def prepare(root, trial, out):
    """Run once per fresh process so peak RSS belongs to this trial."""
    key, first, last = TRIALS[trial]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    session = Session(key, root=root)

    def frames():
        return (f for f in session.iter_frames() if f["frame_id"] >= first)

    start = perf_counter()
    poses = predict(session, frames(), ["landmark"])
    elapsed = perf_counter() - start
    runtime = dict(device="CPU " + platform.processor(), os=platform.platform(),
                   threads=cv2.getNumThreads(), elapsed_s=elapsed,
                   fps=len(poses["landmark"]) / elapsed, peak_rss_MiB=_peak_mib())
    if key == "fa78eaa6":
        poses.update(predict(session, frames(), [m for m in METHODS if m != "landmark"]))
    hashes = {m: save_poses(out / f"{m}.jsonl", seq) for m, seq in poses.items()}
    exported = _export(session, first, last, out / "input")
    report = dict(trial=trial, inputs=inputs(session), export=exported,
                  landmark_runtime=runtime, pose_sha256=hashes)
    save_report(out, report)
    return report
