"""Make a closed synthetic camera sequence and a matching Qt map, using no recordings."""
import argparse
import base64
import json
from math import cos, sin, tau
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo

import cv2
import numpy as np

from agv_system.phase12.fastest import PADS
from virtual_track.reconstruction.geometry._projection import pixels_to_body
from virtual_track.reconstruction.pose._drive import _DRIVE, targets

DEFAULT = Path(__file__).resolve().parent / "sample_data"
RADIUS = .36
SIZE = 1024
COUNT = 240
SOURCE = "jetank-synthetic-v1"
COLORS = dict(home=(27, 205, 250), orange=(27, 119, 245), green=(84, 160, 22),
              purple=(185, 62, 142), blue=(212, 118, 34), red=(42, 49, 224))


def dump(value):
    return json.dumps(value, separators=(",", ":"), allow_nan=False)


def png(image):
    ok, data = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not ok:
        raise ValueError("PNG encoding failed")
    return data.tobytes()


def point(angle, radius=RADIUS):
    return .5 + radius * cos(angle), .5 + radius * sin(angle)


def mat():
    # The renderer uses screen y-down. The preview's legacy recorded surface is rotated 180°.
    rng = np.random.default_rng(153)
    surface = np.full((SIZE, SIZE, 3), (215, 225, 230), np.uint8)
    for u in range(0, SIZE, 64):
        cv2.line(surface, (u, 0), (u, SIZE), (205, 214, 218), 2)
        cv2.line(surface, (0, u), (SIZE, u), (205, 214, 218), 2)
    for x, y, radius, gray in rng.integers((0, 0, 1, 152), (SIZE, SIZE, 4, 214), (3700, 4)):
        cv2.circle(surface, (int(x), int(y)), int(radius), (int(gray),) * 3, -1)
    center = SIZE // 2, SIZE // 2
    cv2.circle(surface, center, int(.475 * SIZE), (172, 185, 189), 3, cv2.LINE_AA)
    cv2.circle(surface, center, int(.237 * SIZE), (172, 185, 189), 3, cv2.LINE_AA)
    cv2.putText(surface, "JETANK", (386, 508), cv2.FONT_HERSHEY_DUPLEX, 2, (105, 116, 121), 4, cv2.LINE_AA)
    cv2.putText(surface, "SYNTHETIC", (420, 557), cv2.FONT_HERSHEY_DUPLEX, 1, (114, 126, 130), 2, cv2.LINE_AA)
    path = [point(i * tau / COUNT) for i in range(COUNT)]
    zones = []
    for i, key in enumerate(PADS):
        x, y = point(-i * tau / len(PADS))
        corners = [(x + u * .059, y + v * .059) for u, v in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        box = np.rint(np.array(corners) * SIZE).astype(np.int32)
        cv2.fillConvexPoly(surface, box, COLORS[key], cv2.LINE_AA)
        for dx, dy in rng.integers(-53, 54, (50, 2)):
            at = (int(SIZE*x+dx), int(SIZE*y+dy))
            cv2.circle(surface, at, 2, tuple(int(c*.72) for c in COLORS[key]), -1)
        cv2.polylines(surface, [box], True, (251, 251, 251), 4, cv2.LINE_AA)
        zones.append(dict(key=key, center=(1-x, 1-y), polygon=[(1-a, 1-b) for a, b in corners]))
    cv2.circle(surface, center, round(RADIUS * SIZE), (28, 30, 29), 18, cv2.LINE_AA)
    # Qt crops to a central panel. Fit the texture and every annotation together,
    # keeping the camera projection on the original full-size mat.
    def fit(p):
        return [.5 + .75 * (c - .5) for c in p]

    for zone in zones:
        zone["center"] = fit(zone["center"])
        zone["polygon"] = [fit(p) for p in zone["polygon"]]
    inset = SIZE // 8
    panel = np.full_like(surface, (211, 220, 226))
    panel[inset:-inset, inset:-inset] = cv2.resize(
        surface, (SIZE-2*inset, SIZE-2*inset), interpolation=cv2.INTER_AREA)
    scene = dict(texture=base64.b64encode(png(panel[::-1, ::-1])).decode("ascii"),
                 path=[fit((1-x, 1-y)) for x, y in path], zones=zones)
    return surface, scene


def camera():
    rows, cols = np.indices((224, 224))
    ground, valid = pixels_to_body(np.column_stack([cols.ravel(), rows.ravel()]))
    # Offset invalid pixels outside the mat. Never record reference poses in camera rows.
    forward, left = np.where(valid[:, None], ground, 0).reshape(224, 224, 2).transpose(2, 0, 1)
    return forward, left, valid.reshape(224, 224)


def render(surface, rays, angle, sign):
    forward, left, valid = rays
    x, y = point(angle)
    yaw = angle + sign * tau / 4
    u = x + cos(yaw) * forward + sin(yaw) * left
    v = y + sin(yaw) * forward - cos(yaw) * left
    image = cv2.remap(surface, (SIZE*u).astype("f"), (SIZE*v).astype("f"),
                      cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(142, 145, 147))
    image[~valid] = (142, 145, 147)
    path = []
    dark = image.max(axis=2) < 68
    for row in range(215, 25, -10):
        hits = np.flatnonzero(dark[row])
        if hits.size:
            path.append([int(np.median(hits)), row])
    # Only attach an observation when the corresponding pigment is visible.
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hues = hsv[:, :, 0][hsv[:, :, 1] > 135]
    landmark = None
    if hues.size >= 200:
        hue = int(np.median(hues))
        landmark = next(name for bound, name in ((10,"red"), (22,"orange"), (40,"yellow"),
                            (90,"green"), (117,"blue"), (155,"purple"), (181,"red")) if hue < bound)
    return image, path, landmark


def steady(sign):
    # Solve for the steady-state turn of the fitted simulator. Numbers are synthetic inputs.
    lo, hi = .25, .65
    for _ in range(32):
        inner = (lo + hi) / 2
        pair = (.75, inner) if sign == 1 else (inner, .75)
        speed, rate, _ = targets(*pair, _DRIVE)
        if speed > RADIUS * abs(rate):
            hi = inner
        else:
            lo = inner
    if rate * sign >= 0 or abs(abs(speed / rate) - RADIUS) > 1e-6:
        raise ValueError("Incompatible drive profile")
    return pair, tau / abs(rate) / COUNT


def sequence(folder, surface, rays, direction):
    sign = 1 if direction == "cw" else -1
    pair, dt = steady(sign)
    key = "synthetic-" + direction
    entries = []
    with (folder / (key + ".jsonl")).open("x", encoding="utf8", newline="\n") as log, \
            ZipFile(folder / (key + ".zip"), "x") as archive:
        for n in range(COUNT + 1):
            t = round(n * dt, 6)
            image, path, color = render(surface, rays, sign * tau * n / COUNT, sign)
            name = "frames/{:08d}.png".format(n)
            archive.writestr(ZipInfo(name), png(image))
            meta = dict(frame=n, capture_mono_s=t, camera_pts_ns=round(t * 1e9))
            entries.append(dict(meta, image=name))
            moving = n < COUNT
            pwm = pair if moving else (0., 0.)
            row = dict(meta, kind="frame", mono_s=t, policy_pwm=pwm, command_pwm=pwm,
                       command_sent_mono_s=t, track_observation=dict(path=path, landmark=color))
            motor = dict(kind="motor", frame=n, mono_s=t, capture_mono_s=t, seq=n+1,
                         left_pwm=pwm[0], right_pwm=pwm[1], deadline_mono_s=round(t+.2, 6),
                         action="set_motors_returned" if moving else "stop_returned", reason="synthetic")
            log.write(dump(row) + "\n" + dump(motor) + "\n")
        archive.writestr(ZipInfo("manifest.json"), dump(dict(source=SOURCE, run_id=key, frames=entries)))
    return dict(session_key=key, run_id=key, log=key+".jsonl", frame_archive=key+".zip",
                source=SOURCE, frames=len(entries), duration_s=entries[-1]["capture_mono_s"])


def generate(folder=DEFAULT):
    folder = Path(folder).absolute()
    if folder.exists() or folder.is_symlink():
        raise FileExistsError("Choose a new destination. No existing data will be replaced.")
    folder.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder.parent, prefix=".sample-") as work:
        temp = Path(work) / "data"
        temp.mkdir()
        surface, scene = mat()
        rays = camera()
        sessions = [sequence(temp, surface, rays, direction) for direction in ("ccw", "cw")]
        (temp / "synthetic-scene.json").write_text(dump(dict(source=SOURCE, after=scene)), encoding="utf8")
        (temp / "index.json").write_text(dump(dict(source=SOURCE, sessions=sessions)), encoding="utf8")
        temp.rename(folder)
    return sessions


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    result = generate(parser.parse_args().output)
    for item in result:
        print(item["session_key"], item["frames"], "frames", item["duration_s"], "s")
