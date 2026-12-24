"""Compare a finished upload folder against the frozen model and original-mat controller on PC."""
import argparse
import io
import json
from pathlib import Path
import sys
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import onnxruntime as ort
from PIL import Image


def verify(kit, upload):
    sys.path.insert(0, str(upload))
    from edge_runtime import EdgeDecoder, edge_crops
    from jetank_setup import drive_step, make_controller, reference
    from road_control import FieldController
    from road_lab import MEAN, STD, sigmoid

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    def session(path):
        return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    original = session(kit / "models/road_field_fp32.onnx")
    core = session(upload / "road_core.onnx")
    decoder = EdgeDecoder(upload / "edge_geometry.npz")
    def predictions(rgb):
        image = np.ascontiguousarray(((rgb.astype(np.float32) / 255. - MEAN) / STD).transpose(2, 0, 1)[None])
        crops = edge_crops(image)
        learned = core.run(None, {"image": image, "edge_crops": crops})
        return decoder.decode(image, crops, *learned), original.run(None, {"image": image})

    rows = [json.loads(line) for line in (kit / "data/manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    paths = [row["image"] for row in rows if row["split"] == "test"]
    y, x = np.indices((224, 224))
    gradient = np.stack((x, y, (x + y) % 256), axis=-1).astype(np.uint8)
    worst = np.zeros(3)
    with ZipFile(kit / "data/edge_and_corner_2272.zip") as archive:
        for name in [None] + paths:
            rgb = np.array(Image.open(io.BytesIO(archive.read(name))).convert("RGB")) if name else gradient
            actual, expected = predictions(rgb)
            worst = np.maximum(worst, [np.abs(a - b).max() for a, b in zip(actual, expected)])
            for i in (1, 2):
                np.testing.assert_array_equal(sigmoid(actual[i]) >= .6, sigmoid(expected[i]) >= .6)
    assert np.all(worst < [.005, .05, .05]), worst
    print("{} images; max difference (px, point logit, road logit): {}; identical visibility gates".format(len(paths)+1, worst))

    spec = reference(upload)
    selected = json.loads((kit / "reports/selection.json").read_text(encoding="utf-8"))
    assert spec["settings"] == selected["settings"]
    for direction in ("fwd", "rev"):
        demo = kit / "data" / ("teaching_" + direction + ".npz")
        with np.load(demo, allow_pickle=False) as data:
            frames = data["rgb"][:28]
            calibration = json.loads(str(data["calibration"]))
        # Offline synthetic fixture. Never write a measured profile or open a motor.
        try:
            make_controller("taught", upload, upload / "absent-calibration.json", spec)
        except ValueError:
            pass
        else:
            raise AssertionError("Missing measured profile was accepted")
        with patch("road_control.measured_profile", return_value=calibration):
            device = make_controller("taught", upload, demo, spec)
        cfg = selected["settings"]
        replay = FieldController("taught", dict(calibration, teaching_map=kit / "steering/original_mat.npz",
            edge_band=cfg["edge_band"], entry_margin=cfg["entry_margin_m"], edge_lead_s=cfg["edge_lead_s"],
            corner_timing=cfg["corner_timing"]), cfg["lookahead_m"], cfg["curve_scale"])
        moved = matched = 0
        for i, rgb in enumerate(frames):
            actual, expected = predictions(rgb)
            def control_inputs(result):
                return result[0][0], sigmoid(result[1][0]), float(sigmoid(result[2][0, 0]))
            ap, av, ar = control_inputs(actual)
            ep, ev, er = control_inputs(expected)
            now = 10. + i / 21.
            acquire = device.policy.navigator.pose is None and ar >= .6 and av[0] >= .6
            command, _ = drive_step(device, rgb[:, :, ::-1], ap, av, ar, .39, now, now - .032)
            if acquire:
                assert command is None
                replay.stop("map_acquire")
                replay.policy.navigator.locate(rgb)
                continue
            other, _ = replay.step(ep, ev, er, .39, now, now - .032, rgb=rgb)
            assert (command is None) == (other is None)
            if command is not None:
                np.testing.assert_allclose(command, other, rtol=0., atol=1e-5)
                moved += 1
                matched += int(bool(device.policy.choice.get("map_match")))
        assert moved and matched
        print("{}: {} matching PWM pairs, {} matched to the teaching map".format(direction, moved, matched))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kit", type=Path)
    parser.add_argument("upload", type=Path)
    args = parser.parse_args()
    verify(args.kit.resolve(), args.upload.resolve())
