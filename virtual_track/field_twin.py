"""Photographed original mat projected through the chassis camera. Ground truth stays in the scorer/teacher."""
import copy
import json
import math
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "mobilenetv2_tools"))
from jetank_ml.camera import rays
from reference_map import map_layout


def initial_profile():
    cfg = json.loads((HERE / "config.json").read_text(encoding="utf8"))
    camera = copy.deepcopy(cfg["camera"])
    f = math.hypot(camera["capture_width"], camera["capture_height"]) / (2 * math.radians(camera["diagonal_fov_deg"] / 2))
    camera["intrinsics_px"] = {"fx": 224 * f / camera["capture_width"], "fy": 224 * f / camera["capture_height"], "cx": 112., "cy": 112.}
    drive = copy.deepcopy(cfg["drive"])
    drive.update(left_deadband=drive["motor_deadband"], right_deadband=drive["motor_deadband"], coast_time_s=drive["time_constant_s"])
    return dict(schema=1, status="unmeasured", source="simulator_prior", camera=camera, drive=drive,
                mat_side_m=cfg["track"]["map_side_m"], line_width_m=cfg["track"]["line_width_m"],
                appearance={"black_rgb": [0., 0., 0.], "gain_rgb": [1., 1., 1.], "blur_px": 0., "motion_blur_px": 0., "exposure_jitter": 0.})


def approved(profile):
    gates = profile.get("heldout", {})
    return (profile.get("status") == "heldout_pass" and profile.get("source") == "physical_recordings"
            and all(gates.get(k) is True for k in ("optics", "straight", "sharp_left", "sharp_right", "coast"))
            and bool(profile.get("timing_pairs")) and bool(profile.get("evidence")))


class MatCamera:
    def __init__(self, profile, *, texture_dir=None):
        self.p = profile
        tex = Path(texture_dir) if texture_dir is not None else HERE / "assets"
        self.texture = np.array(Image.open(tex / "mat_albedo.png").convert("RGB"))
        ink = np.array(Image.open(tex / "mat_semantic.png"))[:, :, 0] == 1
        self.carpet = np.array(Image.open(tex / "carpet_albedo.png").resize((360, 360)))
        self.layout = map_layout(profile["mat_side_m"], "assets/reference_paths.json")
        side = profile["mat_side_m"]
        n = self.texture.shape[0]
        outer = np.asarray(self.layout["outer_points"])

        def pixels(points):
            return np.rint((np.asarray(points) / side * [1, -1] + .5) * (n - 1)).astype(np.int32)
        if profile.get("measured_ink"):
            distance = cv2.distanceTransform(ink.astype(np.uint8), cv2.DIST_L2, 5)
            centers = pixels(outer).clip(0, n - 1)
            radii = distance[centers[:, 1], centers[:, 0]]
            native_width = 2 * float(np.median(radii[radii > 2]))
            change = int(round((profile["line_width_m"] * (n - 1) / side - native_width) * .5))
            if abs(change) > 0:
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * abs(change) + 1,) * 2)
                binary = ink.astype(np.uint8)
                expanded = (cv2.dilate(binary, kernel) if change > 0 else cv2.erode(binary, kernel)).astype(bool)
                changed = expanded != ink
                donor = ink if change > 0 else ~ink
                _, nearest = cv2.distanceTransformWithLabels((~donor).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
                colors = np.zeros((nearest.max() + 1, 3), np.uint8)
                colors[nearest[donor]] = self.texture[donor]
                self.texture[changed] = colors[nearest[changed]]
                ink = expanded
        dists = []
        for lines, closed in (([outer], True), (self.layout["branches"], False)):
            seed = np.ones(ink.shape, np.uint8)
            for line in lines:
                cv2.polylines(seed, [pixels(line)], closed, 0, 1)
            dists.append(cv2.distanceTransform(seed, cv2.DIST_L2, 3))
        self.labels = np.where(ink, np.where(dists[0] <= dists[1], 1, 2), 0).astype(np.uint8)
        y, x = np.mgrid[:224, :224]
        self.sensor_pixels = np.c_[x.ravel() + .5, y.ravel() + .5]
        self.configure(profile["camera"])

    def configure(self, camera):
        self.camera = camera
        intr = camera["intrinsics_px"]
        r = rays(self.sensor_pixels, dict(intr, distortion=camera["fisheye_coefficients"]))
        p = math.radians(camera["pitch_down_deg"])
        s, c = math.sin(p), math.cos(p)
        down = c * r[:, 1] + s * r[:, 2]
        scale = (camera["height_m"] - .003) / np.maximum(down, 1e-4)
        self.forward = (camera["forward_offset_m"] + scale * (c * r[:, 2] - s * r[:, 1])).reshape(224, 224).astype(np.float32)
        self.left = (camera["lateral_offset_m"] - scale * r[:, 0]).reshape(224, 224).astype(np.float32)
        self.ground = (down > .015).reshape(224, 224)

    def render(self, pose, exposure=1., yaw_rate=0.):
        x, y, angle = pose
        c, s = math.cos(angle), math.sin(angle)
        gx = x + c * self.forward - s * self.left
        gy = y + s * self.forward + c * self.left
        side = self.p["mat_side_m"]
        u = (gx / side + .5) * (self.texture.shape[1] - 1)
        v = (.5 - gy / side) * (self.texture.shape[0] - 1)
        rgb = cv2.remap(self.texture, u, v, cv2.INTER_LINEAR)
        label = cv2.remap(self.labels, u, v, cv2.INTER_NEAREST)
        outside = (u < 0) | (v < 0) | (u >= self.texture.shape[1]) | (v >= self.texture.shape[0])
        self.on_mat = self.ground & ~outside
        if outside.any():
            floor = cv2.remap(self.carpet, (gx % 0.72) * 500, (gy % 0.72) * 500, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
            rgb[outside] = floor[outside]
        rgb[~self.ground] = 128
        label[~self.ground] = 0
        app = self.p["appearance"]
        sigma = app["blur_px"]
        if sigma > .05:
            rgb = cv2.GaussianBlur(rgb, (0, 0), sigma)
        length = min(11, max(1, int(round(abs(yaw_rate) * app.get("motion_blur_px", 0.)))))
        if length > 1:
            rgb = cv2.blur(rgb, (length, 1))
        rgb = np.clip((rgb * np.asarray(app["gain_rgb"], np.float32) + np.asarray(app["black_rgb"], np.float32)) * exposure, 0, 255).astype(np.uint8)
        return rgb, label


def sensor_rows(camera, pose, route, rows):
    """Project the continuous outer strand and return all front-facing row intersections."""
    from jetank_ml.camera import project
    x, y, yaw = pose
    p = math.radians(camera["pitch_down_deg"])
    s, c = math.sin(p), math.cos(p)
    ext = np.array([[0, -s, c, camera["forward_offset_m"]], [-1, 0, 0, camera["lateral_offset_m"]],
                  [0, -c, -s, camera["height_m"]], [0, 0, 0, 1.]])
    co, si = math.cos(yaw), math.sin(yaw)
    body = np.array([[co, -si, 0, x], [si, co, 0, y], [0, 0, 1, 0], [0, 0, 0, 1]])
    tf = body @ ext
    world = np.column_stack((route, np.full(len(route), .003)))
    cam = dict(camera["intrinsics_px"], width=224, height=224, distortion=camera["fisheye_coefficients"])
    uv = project(world, cam, tf)[0]
    front = ((world - tf[:3, 3]) @ tf[:3, 2]) > 0
    nxt = np.roll(uv, -1, axis=0)
    out = []
    for row in rows:
        cross = (uv[:, 1] <= row) != (nxt[:, 1] <= row)
        ids = np.where(cross & front & np.roll(front, -1))[0]
        t = (row - uv[ids, 1]) / (nxt[ids, 1] - uv[ids, 1])
        out.append(uv[ids, 0] + t * (nxt[ids, 0] - uv[ids, 0]))
    return out
