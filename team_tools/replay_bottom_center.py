"""Compare a bottom-row steering ZIP with the commands in paired physical camera logs (PC only)."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys
import tempfile
from zipfile import ZipFile

import cv2
import numpy as np
import onnxruntime as ort
from field_recordings import ROOT, load, records, save, sha


def audit(log_dir, session, labels, tolerance, previous_hash, kit, model, controller, image_stats, review=None):
    log = next(log_dir.glob("*" + session + ".jsonl.gz"))
    events = records(log)
    head, end = events[0], events[-1]
    if head["model_onnx_sha256"] != kit["model_sha256"] or head["controller_sha256"] != previous_hash:
        raise ValueError("Unexpected recorded model or controller")
    frames = {r["frame"]:r for r in events if r["kind"] == "frame"}
    responses = {r["frame"]:r for r in events if r["kind"] == "motor"
                 and r.get("frame") is not None and r.get("reason") not in ("worker_exit","lease_expired")
                 and r["action"] in ("set_motors_returned", "stop_returned", "already_stopped")}
    clip = log_dir / head["clip_file"]
    if not clip.is_file():
        partial = end.get("clips", {}).get("partial")
        if partial != clip.name + ".partial":
            raise ValueError("No matching partial recording in this session's end event")
        clip = log_dir / partial
    mean, std = np.float32([.485, .456, .406]), np.float32([.229, .224, .225])
    ctl = controller(kit["steering"])
    types = Counter()
    readings = []
    checks = []
    n_driver = differences = 0
    with ZipFile(clip) as z:
        names = [n for n in z.namelist() if re.fullmatch(r"frames/\d+\.png", n)]
        by_id = {int(Path(n).stem): n for n in names}
        ids = sorted(by_id)
        if not ids or len(names) != len(ids) or set(ids) - frames.keys():
            raise ValueError("Repeated, empty or unmatched camera frame")
        manifest = "manifest.json" in z.namelist()
        if manifest:
            meta = json.loads(z.read("manifest.json"))
            if meta["run_id"] != head["run_id"] or len(meta["frames"]) != len(ids):
                raise ValueError("Incorrect camera manifest")
            for i, m in zip(ids, meta["frames"]):
                if (m["frame"] != i or m["image"] != by_id[i] or
                        any(m[k] != frames[i][k] for k in ("capture_mono_s", "camera_pts_ns"))):
                    raise ValueError("Camera frame or clock mismatch")
        elif end.get("clips", {}).get("frames") != len(ids) or clip.suffix != ".partial":
            raise ValueError("Unverified partial recording")
        previous_id = None
        for i in ids:
            frame = frames[i]
            if previous_id is not None and i != previous_id+1:
                ctl.stop("missing_clip_frame")
            previous_id = i
            im = cv2.imdecode(np.frombuffer(z.read(by_id[i]), np.uint8), cv2.IMREAD_COLOR)
            if im is None or im.shape != (224, 224, 3):
                raise ValueError("Invalid camera pixels")
            stats = image_stats(im[::8, ::8, ::-1])
            if any(not np.allclose(v, frame["sampled_image"][k], rtol=0., atol=1.e-6) for k,v in stats.items()):
                raise ValueError("Raw pixels do not match the sampled capture in the physical log")
            normalized = (im[:, :, ::-1].astype(np.float32)/255. - mean)/std
            logits, turn = model.run(None, {"image":np.ascontiguousarray(normalized.transpose(2,0,1)[None])})
            values = np.exp(logits[0] - logits[0].max(axis=0))
            ctl.frame_mask, ctl.frame_turn = values/values.sum(axis=0), float(turn.item())
            pair, _ = ctl.step(im, frame["slider_pwm"], frame["control_mono_s"], frame["capture_mono_s"])
            if pair and frame["control_end_mono_s"]-frame["capture_mono_s"] >= .2:
                ctl.stop("stale_after_steering")
                pair = None
            if review is not None:
                review.observe(frame,ctl,pair)
            old = frame["command_pwm"]
            motor = responses.get(i)
            if motor and np.allclose(old, [motor["left_pwm"], motor["right_pwm"]], rtol=0., atol=1.e-6):
                n_driver += 1
            differences += bool(any(old)) != bool(pair)
            contact = ctl.observation.get("bottom_contact")
            action = (ctl.choice or {}).get("action", "hold")
            types[action] += 1
            if contact is not None:
                error = 111.5 - contact["x"]
                scale = np.sign(error) / frame["slider_pwm"]
                readings.append([error, (old[1]-old[0])*scale, (pair[1]-pair[0])*scale])
            if str(i) in labels:
                ref = labels[str(i)]
                measured = None if contact is None else contact["x"]
                if isinstance(ref, int):
                    ok = measured is not None and abs(ref-measured) <= tolerance
                elif ref == "absent":
                    ok = measured is None and not pair
                else:
                    ok = None
                checks.append(dict(frame=i, reference=ref, measured=measured, passed=ok))
    ctl.close()
    a = np.asarray(readings, dtype=float).reshape(-1,3)
    far = a[np.abs(a[:,0]) >= 20.]
    def counts(column):
        return dict(toward=int((column>.03).sum()), opposite=int((column<-.03).sum()),
                    neutral=int((np.abs(column)<=.03).sum()))
    return dict(run_id=head["run_id"], log_sha256=sha(log), clip_sha256=sha(clip),
                slider=sorted({f["slider_pwm"] for f in frames.values()}), end=end.get("reason"),
                logged=len(frames), paired=len(ids), missing=sorted(frames.keys()-by_id.keys()),
                has_manifest=manifest, motor_matches=n_driver, movement_mismatches=differences,
                source=types, bottom_abs_error_p50_p95=np.percentile(abs(a[:,0]),[50,95]).tolist() if len(a) else None,
                offset_at_least_20px=dict(frames=len(far), recorded=counts(far[:,1]), replay=counts(far[:,2])),
                observations=checks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("log_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--labels",type=Path,default=ROOT/"reports/bottom_center_probes_2026-11-26.json")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    data = load(args.labels)
    with tempfile.TemporaryDirectory() as temp:
        with ZipFile(args.archive) as z:
            z.extractall(temp)
        folder = Path(temp)/"JETANK_Drive"
        kit = load(folder/"drive.json")
        if kit["steering"]["steering_policy"] != "bottom_center" or any(sha(folder/n)!=h for n,h in kit["files"].items()):
            raise ValueError("Unexpected steering package or file digest")
        sys.path.insert(0,str(folder))
        from mat_drive import MatDrive
        from road_log import _image_stats
        opts = ort.SessionOptions()
        opts.inter_op_num_threads = opts.intra_op_num_threads = 1
        model = ort.InferenceSession(str(folder/"road.onnx"),opts,providers=["CPUExecutionProvider"])
        runs = {}
        for session, labels in data["sessions"].items():
            review = None
            if data.get("review") == "yellow_rectangle":
                from review_yellow import YellowReview
                review = YellowReview(labels)
            run = audit(args.log_dir, session, {} if review else labels, data.get("tolerance_px", 0.),
                        data["previous_controller_sha256"], kit, model, MatDrive, _image_stats, review)
            if review is not None:
                run["yellow_rectangle"] = review.result()
            runs[session] = run
    save(args.output, dict(zip_sha256=sha(args.archive), controller=kit["controller_sha256"],
                           model=kit["model_sha256"], sessions=runs))


if __name__ == "__main__":
    main()
