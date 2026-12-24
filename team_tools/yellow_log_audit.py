"""Identify field runtimes and audit paired inference, commanded PWM and driver returns."""
import argparse
from collections import Counter, defaultdict
from itertools import groupby
import gzip
import hashlib
from zipfile import ZipFile
import json
from pathlib import Path

import numpy as np


def inspect(path):
    opener=gzip.open if path.suffix==".gz" else open
    with opener(path,"rt",encoding="utf8") as f:records=[json.loads(line) for line in f]
    header, end = records[0], records[-1]
    frames = [r for r in records if r["kind"] == "frame"]
    motors = [r for r in records if r["kind"] == "motor"]
    ack = defaultdict(list)
    for m in motors:
        ack[m.get("frame")].append(m)
    mismatches = []
    for f in frames:
        if not any(m["reason"] in ("fresh_command","zero_command") and
                   np.allclose(f["command_pwm"], [m["left_pwm"],m["right_pwm"]], atol=1e-6,rtol=0)
                   for m in ack[f["frame"]]):
            mismatches.append(f["frame"])
    periods = []
    for stopped, group in groupby(enumerate(frames), lambda v:max(v[1]["command_pwm"]) == 0):
        idx = list(group)
        if not stopped:continue
        i, first = idx[0]; j, last = idx[-1]
        t = frames[min(j+1,len(frames)-1)]["mono_s"]-first["mono_s"]
        window = frames[max(0,i-12):i+1]
        periods.append(dict(start=first["frame"],end=last["frame"],frames=len(idx),seconds=t,
            counts=dict(Counter(r.get("control_cause",r["reason"]) for _,r in idx)),
            approach=[{k:r[k] for k in ("frame","points_px","point_prob","road_prob","command_pwm","mono_s")} for r in window]))
    clip_summary=None
    if end.get("clips") and end["clips"].get("file"):
        clip=path.parent/end["clips"]["file"]
        if clip.is_file():
            with ZipFile(clip) as z:
                manifest=json.loads(z.read("manifest.json"))
                if manifest["run_id"]!=header["run_id"] or z.testzip() is not None:raise ValueError("Invalid camera clip")
                capture={r["frame"]:r for r in records if r["kind"] in ("frame","post_stop_frame")}
                for im in manifest["frames"]:
                    fr=capture[im["frame"]]
                    if im["camera_pts_ns"]!=fr["camera_pts_ns"] or im["image"] not in z.namelist():raise ValueError("Unpaired capture")
                ids=[v["frame"] for v in manifest["frames"]]
                clip_summary=dict(path=clip.name,run_id=manifest["run_id"],split=manifest["split"],dropped=manifest["dropped_frames"],
                    frames=len(ids),first=min(ids),last=max(ids),drive=sum(capture[i]["kind"]=="frame" for i in ids),
                    post_stop=sum(capture[i]["kind"]=="post_stop_frame" for i in ids),sha256=hashlib.sha256(clip.read_bytes()).hexdigest())
    return dict(file=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),schema=header["schema_version"],
        checkpoint=header.get("model_checkpoint_sha256"),onnx=header.get("model_onnx_sha256"),
        controller=header.get("controller"),engine=header["files"][0],direction=header.get("direction"),
        clip_enabled=header.get("capture_clips"),has_pixels=clip_summary is not None,clip=clip_summary,
        sections=sorted(set(r.get("section","") for r in frames)),frames=len(frames),returns=len(motors),
        recorded_s=frames[-1]["mono_s"]-frames[0]["mono_s"],slider=dict(Counter(r["slider_pwm"] for r in frames)),
        paired=len(frames)-len(mismatches),unmatched_frames=mismatches,stale=sum(not r["camera_fresh"] for r in frames),
        road_failed=sum(not r["road_pass"] for r in frames),near_failed=sum(not r["point_pass"][0] for r in frames),
        gated=sum(not (r["point_pass"][0] and r["road_pass"]) for r in frames),
        visibility_with_motion=sum(not (r["point_pass"][0] and r["road_pass"]) and max(r["command_pwm"])>0 for r in frames),
        states=dict(Counter(r["state"] for r in frames)),motor_reasons=dict(Counter(r["reason"] for r in motors)),
        pwm_change_peak=[float(x) for x in np.max(abs(np.diff(np.array([r["command_pwm"] for r in frames]),axis=0)),axis=0)],
        predict_p95_ms=float(np.percentile([r["predict_ms"] for r in frames],95)),
        age_p95_ms=float(np.percentile([r["frame_age_ms"] for r in frames],95)),
        stops=periods,events=[r for r in records if r["kind"]=="event"],end=end)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("output",type=Path);p.add_argument("logs",nargs="+",type=Path)
    a=p.parse_args();a.output.write_text(json.dumps([inspect(f) for f in a.logs],indent=1,ensure_ascii=False),encoding="utf8")
