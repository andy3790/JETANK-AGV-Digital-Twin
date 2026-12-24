"""Known-geometry end-to-end fixture for phone tracking, camera/drive fits and held-out gates."""
import argparse
import gzip
import json
from pathlib import Path
import tempfile
from zipfile import ZipFile
import cv2
import numpy as np
from calibrate_field import fit_manifest, drive_values
from field_recordings import save
from field_twin import initial_profile, MatCamera, approved
from drive_model import integrate


def recording(folder, role, profile, offset):
    rng = np.random.default_rng(offset)
    uid = "fixture_" + role
    twin = MatCamera(profile)
    road = np.array(twin.layout["outer_points"])
    i = 94 + offset
    xy = road[i]
    d = road[i + 1] - road[i]
    angle = np.arctan2(d[1], d[0])
    pose = dict(x=xy[0], y=xy[1], yaw=angle)
    vel = (0., 0.)
    actions = [("onset", p, p) for p in (.10, .21, .30)]
    actions += [("straight", .39, .39), ("left", .24, .39), ("right", .39, .24), ("sharp_left", 0., .39), ("sharp_right", .39, 0.)]
    dt = .04
    nframes = 52 * len(actions) + 35
    origin = 101. + offset
    rows = [dict(kind="header", mode="drive", controller="measure", run_id=uid, software_fixture=True)]
    seq = 0
    marks = []
    frame_rows = []
    first = None
    video = folder / (uid + ".avi")
    log = folder / (uid + ".jsonl.gz")
    clips = folder / (uid + ".clips.zip")
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 25, (800, 800))
    if not writer.isOpened():
        raise RuntimeError("MJPEG video writer required for fixture")

    def phone_xy(wx, wy):
        return np.rint([400 + 700 * wx, 400 - 700 * wy]).astype(int)
    with ZipFile(clips, "w") as z:
        for n in range(nframes):
            t = n * dt
            cmd = (0., 0.)
            kind = None
            if n >= 10:
                j, r = divmod(n - 10, 52)
                if j < len(actions) and r < (15 if role == "fit" else 18):
                    kind, lft, rgt = actions[j]
                    cmd = (lft, rgt)
            num = n + 1
            stamp = origin + t
            seq += 1
            active = any(cmd)
            rows.append(dict(kind="frame", frame=num, capture_mono_s=stamp, camera_pts_ns=int(round((n + 1) * dt * 1e9)),
                             command_sent_mono_s=stamp + .011, state="moving_command" if active else "hold",
                             track_observation={"maneuver": kind} if kind else {}, command_pwm=list(cmd), slider_pwm=.39))
            rows.append(dict(kind="motor", mono_s=stamp + .012, seq=seq, frame=num, pipe_dropped=0, left_pwm=cmd[0], right_pwm=cmd[1],
                             action="set_motors_returned" if active else "already_stopped", reason="fresh_command" if active else "zero_command"))
            fr = np.full((800, 800, 3), 190, np.uint8)
            stickers = []
            for off, color in ((.055, (25, 25, 225)), (-.055, (40, 220, 24))):
                center = phone_xy(pose["x"] + off * np.cos(pose["yaw"]), pose["y"] + off * np.sin(pose["yaw"]))
                cv2.circle(fr, tuple(center), 5, color, -1)
                stickers.append(center.tolist())
            if first is None:
                first = stickers
            writer.write(fr)
            if n % 13 == 0:
                rgb, label = twin.render(tuple(pose.values()))
                for y in (206, 176, 146, 116, 86):
                    bands = np.diff(np.r_[False, label[y] == 1, False].astype(np.int8))
                    options = [(a, b - 1) for a, b in zip(np.flatnonzero(bands == 1), np.flatnonzero(bands == -1)) if 2 < a < b < 222 and b - a >= 4]
                    if options:
                        lo, hi = min(options, key=lambda pair: abs(np.mean(pair) - 112))
                        marks.append([num, y, int(lo), int(hi)])
                img = "frame_%05d.png" % num
                ok, enc = cv2.imencode(".png", rgb[:, :, ::-1])
                assert ok
                z.writestr(img, enc.tobytes())
                frame_rows.append(dict(frame=num, camera_pts_ns=rows[-2]["camera_pts_ns"], image=img))
            prev = (rows[-3]["left_pwm"], rows[-3]["right_pwm"]) if n else (0., 0.)
            pose, vel = integrate(pose, vel, *prev, .012, profile["drive"])
            pose, vel = integrate(pose, vel, *cmd, dt - .012, profile["drive"])
        z.writestr("manifest.json", json.dumps(dict(run_id=uid, frames=frame_rows)))
    writer.release()
    rows.append({"kind": "end", "queue_dropped": 0})
    with gzip.open(log, "wt", encoding="utf8") as out:
        for row in rows:
            out.write(json.dumps(row) + "\n")
    return dict(role=role, log=log.name, video=video.name, clips=clips.name,
                corners_px=[[50, 50], [750, 50], [750, 750], [50, 750]], stickers_px=first,
                sync=[[0, 1], [(nframes - 1) * dt, nframes]], outer_ink=marks)


def check():
    actual = initial_profile()
    actual["camera"]["forward_offset_m"] = .16
    actual["drive"] = drive_values([.115, .158, .45, .415, .177, .089, .14])
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        runs = [recording(folder, "fit", actual, 1), recording(folder, "holdout", actual, 4)]
        save(folder / "measurements.json", dict(kind="software_fixture", mat_side_m=1., line_width_m=.02,
             phone_height_m=1.2, marker_height_m=0., marker_spacing_m=.11, phone_foot_xy_m=[0., 0.],
             lens_forward_m=.16, lens_height_m=.09048, runs=runs))
        result = fit_manifest(folder / "measurements.json", folder / "fit", fixture=True)
        comparison = json.loads((folder / "fit/calibration_comparison.json").read_text())
        assert not approved(result)
        assert result["status"] == "fixture_pass", result["heldout"]
        return dict(status=result["status"], heldout=result["heldout"], camera_median_px=comparison["camera_median_px"],
                    per_maneuver=[{k: r[k] for k in ("kind", "straight_rel", "yaw_rel", "coast_error_m")} for r in comparison["after"]],
                    physical_measurements=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("report", type=Path)
    a = p.parse_args()
    v = check()
    save(a.report, v)
    print(v["status"], v["heldout"])
