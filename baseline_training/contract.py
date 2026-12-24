"""Explicit legacy image-space contract. No metric waypoint labels are invented."""
import hashlib
import json

import numpy as np

MEAN = [.485, .456, .406]
STD = [.229, .224, .225]
OUTPUT_NAMES = ["collision_logits", "road_xy"]
OUTPUT_SHAPES = [(1, 2), (1, 2)]


def contract():
    return {
        "schema_version": "jetank-legacy-image-v1",
        "preprocess_version": "rgb01-alexnet-rgb-resnet18-bgr-v1",
        "input": {"width": 224, "height": 224, "color": "RGB", "range": [0, 1],
                  "resize": "reject_non_224", "mirror": False, "lens": "retain_fisheye"},
        "normalization_inside_onnx": {"mean": MEAN, "std": STD,
                                      "collision_color": "RGB", "road_color": "BGR"},
        "collision_classes": ["blocked", "free"],
        "road_coordinates": "filename_percent_minus_50_div_50_image_x_right_y_down",
        "outputs": dict(zip(OUTPUT_NAMES, [list(s) for s in OUTPUT_SHAPES])),
        "route_id": "outer",
        "route_scope": "simulation_profile_only_not_a_training_label",
        "controller": {"version": "legacy-point-sim-v1", "blocked_threshold": .5,
                       "steering_gain": .2, "reference_throttle": .4,
                       "blocked_action": "stop", "derivative_gain": 0.},
    }


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False).encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def preprocess(rgb, spec=None):
    if spec is not None and spec != contract():
        raise ValueError("Unsupported legacy baseline contract")
    rgb = np.asarray(rgb)
    if rgb.shape != (224, 224, 3) or rgb.dtype != np.uint8:
        raise ValueError("Expected full-frame uint8 RGB224")
    return np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32) / 255.
