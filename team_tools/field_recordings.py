"""Read actual camera PTS and motor returns, and audit recorded outer-line incidents."""
import argparse
import gzip
import hashlib
import io
import json
import os
import tempfile
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def development_run_id(version, slider):
    """Resolve an excluded development run from the external historical index only."""
    handoff = os.getenv("JETANK_HANDOFF")
    if not handoff:
        raise ValueError("Set JETANK_HANDOFF to the original field index before scoring")
    sessions = load(Path(handoff) / "index.json")["sessions"]
    matches = [s.get("run_id") for s in sessions
               if s.get("version") == version and s.get("start_slider_pwm") == slider]
    if len(matches) != 1 or not isinstance(matches[0], str) or not matches[0].strip():
        raise ValueError("Missing or ambiguous development run in the field index")
    return matches[0]


def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, prefix=path.name + ".", suffix=".tmp",
                                     encoding="utf-8", delete=False) as stream:
        pending = Path(stream.name)
        try:
            stream.write(payload)
            stream.flush()
        except BaseException:
            stream.close()
            pending.unlink()
            raise
    try:
        os.replace(pending, path)
    finally:
        pending.unlink(missing_ok=True)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def records(path):
    fn = gzip.open if Path(path).suffix == ".gz" else open
    with fn(path, "rt", encoding="utf-8-sig") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if rows[0]["kind"] != "header":
        raise ValueError("Missing drive header")
    return rows


def clip_frames(path, run_id, frames):
    with ZipFile(path) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        if manifest["run_id"] != run_id:
            raise ValueError("Clip belongs to another run")
        previous = -1
        for item in manifest["frames"]:
            n = item["frame"]
            if n <= previous:
                raise ValueError("Duplicate or out-of-order clip")
            previous = n
            if n in frames and item["camera_pts_ns"] != frames[n]["camera_pts_ns"]:
                raise ValueError("Capture PTS mismatch")
            rgb = np.array(Image.open(io.BytesIO(archive.read(item["image"]))).convert("RGB"))
            if rgb.shape != (224, 224, 3):
                raise ValueError("Unexpected field image size")
            yield n, rgb


def timed_commands(rows, strict=False):
    motors = [r for r in rows if r["kind"] == "motor"]
    if strict:
        if (not motors or rows[-1]["kind"] != "end" or rows[-1].get("queue_dropped", 0)
                or any(r.get("pipe_dropped", 0) for r in motors)
                or any(b["seq"] != a["seq"] + 1 for a, b in zip(motors, motors[1:]))):
            raise ValueError("Incomplete motor acknowledgements")
    events = []
    for r in motors:
        t = r["mono_s"]
        pwm = (r["left_pwm"], r["right_pwm"])
        if r["action"] == "set_motors_returned" or r["action"] in ("stop_returned", "already_stopped"):
            if events and t < events[-1][0]:
                raise ValueError("Nonmonotonic driver time")
            if not events or pwm != tuple(events[-1][1:]):
                events.append([t, *pwm])
    return events


def timing(rows):
    acks = {r["frame"]: r for r in rows if r["kind"] == "motor" and r.get("reason") in
          ("fresh_command", "zero_command", "stale_capture")}
    frames = [r for r in rows if r["kind"] == "frame"]
    values = []
    for prev, r in zip(frames, frames[1:]):
        ack = acks.get(r["frame"])
        if ack and r.get("command_sent_mono_s") is not None:
            delta = (r["camera_pts_ns"] - prev["camera_pts_ns"]) * 1e-9
            if delta > 0 and r["frame"] == prev["frame"] + 1:
                values.append([delta, max(0., ack["mono_s"] - r["capture_mono_s"])])
    return frames, acks, values


def audit(folder, annotations, out):
    ann = load(annotations)
    intervals = {n: (l, h) for n, l, h in ann["intervals"]}
    summary = []
    detail = []
    timings = {}
    photographs = []
    for path in sorted(folder.glob("drive_*.jsonl*")):
        rows = records(path)
        header = rows[0]
        uid = header["run_id"]
        frames, acks, pairs = timing(rows)
        by_id = {r["frame"]: r for r in frames}
        nonzero = lambda r: bool(r.get("command_pwm") and any(r["command_pwm"]))
        stops = [r for i, r in enumerate(frames) if i and nonzero(frames[i - 1]) and not nonzero(r)]
        data = dict(run_id=uid, file=path.name, log_sha256=sha(path), controller=header.get("controller", "unrecorded"),
                  frames=len(frames), matched_driver_frames=sum(n in acks for n in by_id),
                  moving_to_zero=len(stops), lease_expirations=sum(r.get("reason") == "lease_expired" for r in rows),
                  actual_images=0, matched_images=0)
        if pairs:
            timings[uid] = pairs
            data["arrival_interval_p95_ms"], data["capture_to_driver_p95_ms"] = (np.percentile(pairs, 95, axis=0) * 1000).tolist()
        if header.get("clip_file") and (folder / header["clip_file"]).is_file():
            clip = folder / header["clip_file"]
            data["clip_sha256"] = sha(clip)
            for n, rgb in clip_frames(clip, uid, by_id):
                data["actual_images"] += 1
                if n not in by_id:
                    continue
                data["matched_images"] += 1
                if uid != ann["run_id"] or n not in intervals:
                    continue
                r = by_id[n]
                ack = acks.get(n)
                lo, hi = intervals[n]
                x = float(r["points_px"][0][0])
                on = lo - .5 <= x <= hi + .5
                category = "visible_stopped" if not nonzero(r) else "wrong_branch_or_off_ink" if not on else "on_outer_ink"
                detail.append(dict(frame=n, pts_ns=r["camera_pts_ns"], interval=[lo, hi], recorded_x=x,
                                   road=r["road_prob"], near=r["point_prob"][0], pwm=r.get("command_pwm"),
                                   ack=None if ack is None else [ack["left_pwm"], ack["right_pwm"]], finding=category))
                if n in (607, 625, 650, 662, 670, 697):
                    im = Image.fromarray(rgb)
                    d = ImageDraw.Draw(im)
                    y = round(ann["row_px"])
                    d.line((lo, y + 3, hi, y + 3), fill="#00efb0", width=3)
                    d.ellipse((x - 4, y - 4, x + 4, y + 4), outline="#ff6738", width=2)
                    photographs.append((n, im, category))
        summary.append(data)
    save(out / "existing_recordings.json", dict(runs=summary, reviewed_run=ann["run_id"], rows=detail,
         label_scope="human-reviewed visible ink intervals, no verified road-absent row in this set"))
    save(out / "observed_timing.json", dict(columns=["capture_interval_s", "capture_to_driver_return_s"], runs=timings))
    if photographs:
        sheet = Image.new("RGB", (3 * 246, ((len(photographs) + 2) // 3) * 264 + 30), "#fafaf8")
        d = ImageDraw.Draw(sheet)
        d.text((8, 6), "Green: reviewed outer ink    Orange: recorded near target", fill="#252d34")
        for i, (n, im, kind) in enumerate(photographs):
            x, y = (i % 3) * 246 + 5, (i // 3) * 264 + 32
            sheet.paste(im, (x, y))
            d.text((x, y + 228), "Frame %d   %s" % (n, kind), fill="#252d34")
        sheet.save(out / "field_evidence.png")
    return summary, detail


if __name__ == "__main__":
    cmd = argparse.ArgumentParser(description=__doc__)
    for key in ("logs", "annotations", "out"):
        cmd.add_argument(key, type=Path)
    a = cmd.parse_args()
    runs, findings = audit(a.logs, a.annotations, a.out)
    print("Runs", len(runs), "matched reviewed frames", len(findings))
