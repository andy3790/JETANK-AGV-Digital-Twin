"""R12 road policy shared by the CPU replay and Jetson motor-double demo."""

import json
from pathlib import Path
import sys

import numpy as np

from .service import Steering

SOURCE = Path(__file__).resolve().parents[2] / "team_tools" / "jetson_upload"
MEAN = np.float32([.485, .456, .406])
STD = np.float32([.229, .224, .225])


def read_profile(folder):
    spec = json.loads((folder / "drive.json").read_text(encoding="utf8"))
    if spec.get("schema") != 1 or not isinstance(spec.get("steering"), dict):
        raise ValueError("expected R12 steering configuration")
    return spec["steering"]


def _source_policy():
    # These four unmodified modules use the flat import layout of the Jetson ZIP.
    for name in ("auto_track", "image_follow", "mat_context", "mat_drive"):
        if name in sys.modules and Path(sys.modules[name].__file__).resolve() != SOURCE / (name + ".py"):
            raise ImportError("conflicting Jetson module: " + name)
    sys.path.insert(0, str(SOURCE))
    try:
        import mat_drive
        return mat_drive
    finally:
        sys.path.remove(str(SOURCE))


class RejoinModel:
    """Load once before the control loop. new_policy() creates isolated history."""

    def __init__(self, runtime):
        import onnxruntime as ort
        folder = Path(runtime)
        self._profile = read_profile(folder)
        self._module = _source_policy()
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self._session = ort.InferenceSession(str(folder / "road.onnx"), options,
                                             providers=["CPUExecutionProvider"])
        self.check_examples(folder)

    def check_examples(self, folder):
        """Check model behavior with three known inputs before starting a run."""
        with np.load(str(folder / "reference.npz"), allow_pickle=False) as ref:
            if any(len(ref[key]) != 3 for key in ("bgr", "logits", "steering")):
                raise ValueError("expected three R12 examples")
            for bgr, expected, turn in zip(ref["bgr"], ref["logits"], ref["steering"]):
                actual, angle = self._raw(bgr)
                np.testing.assert_allclose(actual, expected, rtol=.004, atol=.035)
                np.testing.assert_allclose(angle, turn.item(), rtol=.004, atol=.005)

    def _raw(self, bgr):
        rgb = (bgr[:, :, ::-1].astype(np.float32) / 255. - MEAN) / STD
        tensor = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None])
        logits, turn = self._session.run(["route_logits", "steering"], {"image": tensor})
        if (logits.shape != (1, 3, 56, 56) or turn.shape != (1, 1)
                or not np.isfinite(logits).all() or not abs(turn.item()) <= 1.001):
            raise ValueError("invalid road model output")
        return logits[0], turn.item()

    def predict(self, bgr):
        logits, turn = self._raw(bgr)
        weights = np.exp(logits - logits.max(axis=0))
        return weights / weights.sum(axis=0), turn

    def new_policy(self, *, seconds=None):
        """Optionally retain sub-ms MatDrive timing from the same monotonic clock."""
        return _Rejoin(self, seconds)


class _Rejoin:
    def __init__(self, model, seconds):
        self._model = model
        self._seconds = seconds
        self._ctl = model._module.MatDrive(model._profile)

    def __call__(self, frame, speed, clock):
        prediction = self._model.predict(frame.bgr)
        now = self._seconds() if self._seconds is not None else clock() / 1000
        captured = frame.capture_mono_s if frame.capture_mono_s is not None else frame.capture_ms / 1000
        bgr = frame.bgr
        # Synchronous optical features on the same image as ONNX. MatDrive's
        # internal 'reacquire' already has a valid path on frames one and two.
        ctl = self._ctl
        ctl.frame_mask, ctl.frame_turn = prediction
        previous = ctl.count
        pair, _ = ctl.step(bgr, speed, now, captured)
        if previous and ctl.count == 1:
            # A scene jump reset MatDrive inside step. Break 2A's streak too.
            ctl.stop("discontinuous_path")
            pair = None
        if pair is not None:
            left, right = self._model._module.limit_drive_speed(*pair, speed)
            pair = tuple(min(speed, round(float(v), 6)) for v in (left, right))
        return Steering(bool(ctl.observation.get("path")), pair, ctl.cause,
                        (ctl.choice or {}).get("rejoin_state"))
