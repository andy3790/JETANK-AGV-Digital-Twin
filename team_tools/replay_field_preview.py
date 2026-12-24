"""Score a frozen road ZIP on original camera frames and capture times, on the PC."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from zipfile import ZipFile

import cv2
import numpy as np
import onnxruntime as ort

from field_recordings import ROOT, clip_frames, load, records, save, sha


def score_corner(frames, first, last, sign, key):
    rows = [frames[i] for i in range(first, last + 1)]
    times = [r["capture"] for r in rows] + [frames[last + 1]["capture"]]
    dt = np.diff(times)
    if np.any((dt <= 0.) | (dt >= .20)):
        raise ValueError("Corner window crosses a camera interruption")
    differential = np.array([sign * (r[key][1] - r[key][0]) / r["slider"] for r in rows])
    correct = differential >= .12
    hits = np.flatnonzero(correct[:-1] & correct[1:])
    delay = float(dt[:hits[0]].sum()) if len(hits) else None
    return dict(first_command=first+int(hits[0]) if len(hits) else None, delay_s=delay,
                wrong_s=float(dt[differential <= -.10].sum()), window_s=float(dt.sum()))


def audit(log_dir, sid, windows, points, model, controller, settings, sample_x):
    log_path, = log_dir.glob("*" + sid + ".jsonl.gz")
    clip_path, = log_dir.glob("*" + sid + ".clips.zip")
    events = records(log_path)
    recorded = {r["frame"]: r for r in events if r["kind"] == "frame"}
    with ZipFile(clip_path) as archive:
        manifest = json.loads(archive.read("manifest.json"))
    for item in manifest["frames"]:
        if item["frame"] in recorded and recorded[item["frame"]]["capture_mono_s"] != item["capture_mono_s"]:
            raise ValueError("Capture clock mismatch")
    ctl = controller(settings["steering"])
    mean, std = np.float32([.485, .456, .406]), np.float32([.229, .224, .225])
    by_frame = {}
    path_digest = hashlib.sha256()
    gates = hashlib.sha256()
    probes = {p["frame"]: p for p in points}
    measurements = []
    try:
        for i, rgb in clip_frames(clip_path, events[0]["run_id"], recorded):
            if i not in recorded:
                continue
            r = recorded[i]
            image = (rgb.astype(np.float32)/255. - mean) / std
            logits, turn = model.run(None, {"image": np.ascontiguousarray(image.transpose(2, 0, 1)[None])})
            exponent = np.exp(logits[0] - logits[0].max(axis=0))
            ctl.frame_mask, ctl.frame_turn = exponent / exponent.sum(axis=0), float(turn.item())
            pair, _ = ctl.step(np.ascontiguousarray(rgb[:, :, ::-1]), r["slider_pwm"],
                               r["control_mono_s"], r["capture_mono_s"])
            if pair and r.get("control_end_mono_s", r["control_mono_s"])-r["capture_mono_s"] >= .20:
                ctl.stop("stale_after_steering")
                pair = None
            path_digest.update(json.dumps([i, ctl.path], separators=(",", ":")).encode("ascii"))
            gates.update(bytes([bool(pair)]))
            by_frame[i] = dict(capture=r["capture_mono_s"], slider=r["slider_pwm"],
                               recorded=r["command_pwm"], replay=pair or (0., 0.))
            if i in probes:
                p = probes[i]
                x = sample_x(ctl.path, p["row"])
                low, high = p["interval"]
                measurements.append(dict(frame=i, x=float(x) if x is not None else None,
                                         inside=bool(x is not None and low <= x <= high)))
    finally:
        ctl.close()
    corners = []
    for low, high, side, name, split in windows:
        corners.append(dict(first=low, last=high, direction=side, name=name, split=split,
                            recorded=score_corner(by_frame, low, high, side, "recorded"),
                            replay=score_corner(by_frame, low, high, side, "replay")))
    differences = [max(abs(a-b) for a,b in zip(v["recorded"], v["replay"])) for v in by_frame.values()]
    return dict(run_id=events[0]["run_id"], log=sha(log_path), clip=sha(clip_path),
                recorded_controller=events[0].get("controller_sha256"), frames=len(by_frame),
                unmatched_clip_frames=len(manifest["frames"]) - len(by_frame),
                max_difference_from_logged_pwm=max(differences), movement_sha256=gates.hexdigest(),
                selected_path_sha256=path_digest.hexdigest(), corners=corners, branch=measurements)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("log_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--labels", type=Path, default=ROOT/"reports/field_preview_windows_2026-11-26.json")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    labels = load(args.labels)
    with tempfile.TemporaryDirectory() as temp:
        with ZipFile(args.archive) as archive:
            if archive.testzip() is not None:
                raise ValueError("Invalid ZIP")
            archive.extractall(temp)
        kit = Path(temp)/"JETANK_Drive"
        config = load(kit/"drive.json")
        if any(sha(kit/name) != h for name,h in config["files"].items()):
            raise ValueError("Kit digest mismatch")
        sys.path.insert(0, str(kit))
        from mat_drive import MatDrive, row_x
        opt = ort.SessionOptions()
        opt.inter_op_num_threads = opt.intra_op_num_threads = 1
        net = ort.InferenceSession(str(kit/"road.onnx"), opt, providers=["CPUExecutionProvider"])
        sessions = {}
        for sid in dict.fromkeys(list(labels["windows"])+list(labels["probes"])):
            sessions[sid] = audit(args.log_dir, sid, labels["windows"].get(sid, []),
                                  labels["probes"].get(sid, []), net, MatDrive, config, row_x)
        save(args.output, dict(zip=sha(args.archive), controller=config["controller_sha256"],
                               model=sha(kit/"road.onnx"), sessions=sessions))


if __name__ == "__main__":
    main()
