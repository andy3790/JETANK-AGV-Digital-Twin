"""Replay the previously reviewed S junction against a new mask candidate at the recorded capture times."""
import argparse
from pathlib import Path
import numpy as np
from field_recordings import load, save, records, clip_frames, sha
from field_trials import Inference, AutoTrack


def compare(candidate, folder, annotations, output):
    marks = load(annotations)
    labels = {n:(lo, hi) for n,lo,hi in marks["intervals"]}
    spec = load(candidate/"auto_candidate.json")
    profile = load(candidate/"field_profile.json")
    if sha(candidate/"auto_track.onnx") != spec["sha256"]["auto_track.onnx"]:
        raise ValueError("Candidate ONNX differs from recorded metadata")
    if any("real_"+marks["run_id"] in sessions for sessions in spec["sessions"].values()):
        raise ValueError("Reserve the historical S junction for regression")
    profile["track_probability"] = spec["track_probability"]
    profile["control_space"] = spec.get("control_space", "measured")
    profile.update(spec.get("image_steering", {}))
    model = Inference(candidate/"auto_track.onnx")
    controller = AutoTrack(profile)
    reports = []
    recorded_frames = 0
    for path in sorted(folder.glob("drive_*.jsonl*")):
        rec = records(path)
        header = rec[0]
        if header["run_id"] != marks["run_id"]:
            continue
        frames = {r["frame"]:r for r in rec if r["kind"]=="frame"}
        previous = None
        for n,rgb in clip_frames(folder/header["clip_file"],header["run_id"],frames):
            if n not in frames:
                continue
            if previous is None or n != previous+1:
                controller.stop("missing_recorded_rgb")
            previous = n
            recorded_frames += 1
            r = frames[n]
            outputs = model(rgb)
            logits = outputs[0][0]
            controller.frame_turn = float(outputs[1][0,0]) if len(outputs)>1 else None
            probs = np.exp(logits-logits.max(axis=0))
            controller.frame_mask = probs/probs.sum(axis=0)
            pwm,_ = controller.step(rgb[:,:,::-1],.39,r["control_mono_s"],r["capture_mono_s"])
            if n not in labels:
                continue
            ordered = sorted(controller.observation.get("path",[]),key=lambda xy:xy[1])
            y = marks["row_px"]
            x = None
            if ordered and ordered[0][1]<=y<=ordered[-1][1]:
                x = float(np.interp(y,[v[1] for v in ordered],[v[0] for v in ordered]))
            lo,hi = labels[n]
            reports.append(dict(frame=n,interval=[lo,hi],candidate_x=x,inside=x is not None and lo-.5<=x<=hi+.5,
                                recorded_x=r["points_px"][0][0],recorded_pwm=r["command_pwm"],
                                recorded_slider_pwm=r.get("slider_pwm"),candidate_pwm=pwm,reason=controller.cause))
        break
    if set(labels)!={r["frame"] for r in reports}:
        raise ValueError("Incomplete regression clip")
    save(output,dict(run_id=marks["run_id"],purpose="historical_regression_only",pwm=.39,physical_motion_measured=False,
                     recorded_controller=header.get("controller"),replayed_frames=recorded_frames,
                     frames=reports,on_reviewed_ink=sum(r["inside"] for r in reports)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("candidate","log_folder","annotations","output"):
        p.add_argument(k,type=Path)
    args=p.parse_args()
    compare(args.candidate,args.log_folder,args.annotations,args.output)
