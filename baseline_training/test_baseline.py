import json
import os
from pathlib import Path

import pytest

import numpy as np
from PIL import Image
import torch
from torchvision.transforms import functional as TF

from baseline_training.contract import MEAN, STD, contract, preprocess
from baseline_training.data import Photos, ROOT, build_manifest
from baseline_training.networks import Bundle


@pytest.fixture
def originals():
    root = Path(os.getenv("JETANK_TEST_DATA") or ROOT)
    if not os.getenv("JETANK_TEST_DATA") and not (root / "dataset").is_dir():
        pytest.skip("original photos required, set JETANK_TEST_DATA")
    return root


def test_fixed_holdout_labels_and_no_shared_hashes(originals):
    manifest = build_manifest(originals)
    assert manifest == build_manifest(originals)
    assert manifest["counts"] == {"collision/train": 60, "collision/val": 20, "collision/test": 20,
                                  "road/train": 30, "road/val": 10, "road/test": 10}
    assert len({r["sha256"] for r in manifest["rows"]}) == 150
    for task, label in (("collision", 0), ("collision", 1), ("road", None)):
        rows = [r for r in manifest["rows"] if r["task"] == task and (label is None or r["target"] == label)]
        assert max(r["capture_uuid_time"] for r in rows if r["split"] == "train") < min(r["capture_uuid_time"] for r in rows if r["split"] == "val")
        assert max(r["capture_uuid_time"] for r in rows if r["split"] == "val") < min(r["capture_uuid_time"] for r in rows if r["split"] == "test")


def test_evaluation_is_deterministic_and_preserves_original_bgr(originals):
    row = next(r for r in build_manifest(originals)["rows"] if r["task"] == "road" and r["split"] == "test")
    data = Photos([row], "road", root=originals)
    a, target = data[0]
    b, _ = data[0]
    with Image.open(originals / row["path"]) as image:
        expected = TF.normalize(TF.to_tensor(image)[[2, 1, 0]], MEAN, STD)
    assert torch.equal(a, b) and torch.equal(a, expected)
    assert torch.allclose(target, torch.tensor([(int(v) - 50) / 50 for v in row["path"].split("/")[-1].split("_")[1:3]]))


def test_horizontal_flip_changes_only_x(monkeypatch, originals):
    row = next(r for r in build_manifest(originals)["rows"] if r["task"] == "road")
    data = Photos([row], "road", augment=True, root=originals)
    data.jitter = lambda x: x
    monkeypatch.setattr(torch, "rand", lambda *a: torch.tensor(0.))
    flipped, target = data[0]
    original, original_target = Photos([row], "road", root=originals)[0]
    assert torch.equal(flipped, torch.flip(original, [2]))
    assert target.tolist() == [-original_target[0].item(), original_target[1].item()]


def test_export_wrapper_matches_both_training_preprocessors():
    rgb = np.zeros((224, 224, 3), dtype=np.uint8)
    rgb[:] = [240, 90, 10]
    class Identity(torch.nn.Module):
        def forward(self, x):
            return x
    collision, road = Bundle(Identity(), Identity())(torch.from_numpy(preprocess(rgb, contract())))
    tensor = TF.to_tensor(Image.fromarray(rgb))
    torch.testing.assert_close(collision[0], TF.normalize(tensor, MEAN, STD))
    torch.testing.assert_close(road[0], TF.normalize(tensor[[2, 1, 0]], MEAN, STD))


def test_legacy_contract_rejects_an_unversioned_preprocess_change():
    spec = json.loads(json.dumps(contract()))
    spec["normalization_inside_onnx"]["road_color"] = "RGB"
    with pytest.raises(ValueError):
        preprocess(np.zeros((224, 224, 3), dtype=np.uint8), spec)


def test_legacy_control_uses_correct_sign_and_stops_for_blocked_or_invalid():
    import sys
    sys.path.insert(0, str(ROOT / "virtual_track"))
    from sim_core import choose_sim, validate_config
    from geometry import load_config
    config = load_config()
    spec = contract()
    validate_config(config, spec, "outer")
    clear = np.array([[-5., 5.]])
    right = choose_sim([clear, np.array([[.3, -.02]])], spec, config["drive"])
    left = choose_sim([clear, np.array([[-.3, -.02]])], spec, config["drive"])
    assert right["action"] == "right" and right["left_pwm"] > right["right_pwm"]
    assert left["action"] == "left" and left["left_pwm"] < left["right_pwm"]
    assert choose_sim([-clear, np.array([[.3, -.02]])], spec, config["drive"])["action"] == "stop"
    for point in ([[2., 0.]], [[0., .8]], [[float("nan"), 0.]]):
        assert choose_sim([clear, np.array(point)], spec, config["drive"])["action"] == "stop"


def test_trained_baseline_worker_matches_direct_inference(originals):
    import sys
    sys.path.insert(0, str(ROOT / "virtual_track"))
    from inference_worker import Predictor
    from model_bridge import ModelBridge
    models = sorted((ROOT / "mobilenetv2_tools/runs").glob("real_baseline_*/export/jetank.onnx"))
    if not models:
        pytest.skip("Train the original-photo baseline to run this integration check")
    model = models[-1]
    row = next(r for r in build_manifest(originals)["rows"] if r["split"] == "test")
    with Image.open(originals / row["path"]) as image:
        rgb = np.asarray(image.convert("RGB"))
    bridge = ModelBridge(model, sys.executable)
    try:
        ready = bridge.wait()
        assert ready["metadata"]["kind"] == "legacy_baseline"
        assert ready["contract"] == contract()
        bridge.submit(rgb)
        outputs = bridge.wait()["outputs"]
        expected, _ = Predictor(model).predict(rgb)
        for a, b in zip(outputs, expected):
            np.testing.assert_allclose(a, b, atol=1e-6)
    finally:
        bridge.close()
    assert bridge.process.poll() is not None
