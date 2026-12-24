"""Prepare local phone/camera review pages and collect their exported measurements."""
import argparse
import json
import os
from pathlib import Path
import shutil
from urllib.parse import quote
from PIL import Image
from field_recordings import ROOT, records, clip_frames, save, load


def prepare(log, clips, video, out):
    data = records(log)
    uid = data[0]["run_id"]
    frames = {r["frame"]: r for r in data if r["kind"] in ("frame", "post_stop_frame")}
    out.mkdir(parents=True, exist_ok=False)
    (out / "images").mkdir()
    for n, rgb in clip_frames(clips, uid, frames):
        Image.fromarray(rgb).save(out / "images" / ("%d.jpg" % n), quality=95)
    numbers = sorted(int(p.stem) for p in (out / "images").glob("*.jpg") if int(p.stem) in frames and frames[int(p.stem)]["kind"] == "frame")
    if not numbers:
        raise ValueError("No synchronized camera frames")

    def path(f):
        try:
            return Path(os.path.relpath(f.resolve(), out.resolve())).as_posix()
        except ValueError:
            return f.resolve().as_posix()
    info = dict(log=path(log), clips=path(clips), video=path(video), run_id=uid)
    if not video.is_file():
        raise FileNotFoundError(video)
    # Browsers can read the selected phone recording without loading it into Python memory.
    template = (ROOT / "team_tools/field_review.html").read_text(encoding="utf8")
    template = template.replace("__RECORDING__", json.dumps(dict(run=info, frames=numbers)).replace("<", "\\u003c"))
    template = template.replace("__VIDEO__", quote(info["video"], safe="/:."))
    (out / "review.html").write_text(template, encoding="utf8")
    shutil.copyfile(ROOT / "virtual_track/calibration/map_rectified_reference.jpg", out / "mat.jpg")


def merge(files, output):
    common = None
    runs = []
    for name in files:
        item = load(name)
        if common is None:
            common = item["measurements"]
        if common != item["measurements"]:
            raise ValueError("Mat, camera and sticker measurements differ across runs")
        run = item["run"]
        for key in ("log", "clips", "video"):
            path = (name.parent / run[key]).resolve(strict=True)
            try:
                run[key] = Path(os.path.relpath(path, output.parent.resolve())).as_posix()
            except ValueError:
                run[key] = path.as_posix()
        runs.append(run)
    save(output, dict(common, kind="physical_capture", runs=runs))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("prepare")
    for k in ("log", "clips", "video", "out"):
        q.add_argument(k, type=Path)
    q = sub.add_parser("merge")
    q.add_argument("output", type=Path)
    q.add_argument("reviews", type=Path, nargs="+")
    a = p.parse_args()
    if a.cmd == "prepare":
        prepare(a.log, a.clips, a.video, a.out)
    else:
        merge(a.reviews, a.output)
