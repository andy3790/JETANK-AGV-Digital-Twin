"""Finite Jetson-only observation. No drive service, device commands or image files."""
import argparse
from collections import Counter
import json
from pathlib import Path
from time import monotonic

import cv2
import numpy as np

from agv_system.edge import Frame
from agv_system.edge.rejoin import read_profile, _source_policy
from agv_system.jetson.runtime import NanoModel
from .shadow import Scorer, Observer, checked


class VisualModel(NanoModel):
    def __init__(self, out, runtime):
        from .vision import MaskRunner, _build_core
        self._module = _source_policy()
        self._profile = read_profile(runtime)
        engine = out / "visual.engine"
        if not engine.exists():
            _build_core(out / "visual.onnx", engine)
        self.runner = MaskRunner(engine)
        self.check_examples(runtime)

    @property
    def visual(self):
        return checked(self.runner.arrays["visual"], (1, 128))


def reference(model, scorer, out, runtime):
    largest = changed = 0
    with np.load(str(runtime / "reference.npz"), allow_pickle=False) as ref, \
            np.load(str(out / "expected.npz"), allow_pickle=False) as expected:
        logits = checked(expected["logits"], (3, 16, 3))
        conditions = checked(expected["conditions"], (3, 2))
        for i in range(3):
            model.predict(ref["bgr"][i])
            actual = scorer.logits(model.visual, conditions[i].tolist())
            largest = max(largest, float(np.max(np.abs(logits[i] - actual))))
            changed += int(np.sum(scorer.states(actual) != scorer.states(logits[i])))
    if changed or largest > .002:
        raise ValueError("V6 reference error: {}".format((largest, changed)))
    return dict(road_examples=3, candidates=48, state_mismatch=changed, max_logit_error=largest)


def recorded(model, runtime):
    from agv_system.jetson.__main__ import replay
    result = replay(runtime, model)
    gap = replay(runtime, model, "expired.zip")
    if (result["frames"] != 36 or result["steering_matches"] != 36 or result["mock_differences"]
            or not result["mock_nonzero"] or gap["inhibits"] != ["OBSERVATION_EXPIRED"]
            or gap["mock_nonzero"] != 1 or any(not r["stop_confirmed"] or any(r["final_pwm"])
                                              or r["violations"] for r in (result, gap))):
        raise ValueError((result, gap))
    return dict(scope="recorded R12, motor double only", normal=result, expired=gap)


def camera(model, head, seconds):
    from .vision import Camera
    policy = model.new_policy(seconds=monotonic)
    observer = Observer(head, (0., 0.))  # explicit stationary scenario, not a speed measurement
    sources, latency, inference, total = Counter(), [], [], []
    camera = Camera()
    start = monotonic()
    try:
        while monotonic() - start < seconds:
            bgr, stamp, pts = camera.read()
            frame = Frame("stationary", len(total) + 1, int(stamp * 1000), bgr, pts, stamp)
            t0 = monotonic()
            lane = policy(frame, .4, lambda: int(monotonic() * 1000))
            t1 = monotonic()
            inference.append((t1 - t0) * 1000)
            sources[lane.cause] += 1
            observer.observe(frame, model.visual, int(t1 * 1000))
            t2 = monotonic()
            total.append((t2 - t0) * 1000)
            latency.append((t2 - stamp) * 1000)
    finally:
        camera.close()
    if not total or not observer.observed["fresh"]:
        raise RuntimeError("no fresh camera samples")

    def summary(xs):
        return [round(float(v), 2) for v in np.percentile(xs, (50, 95, 100))]

    return dict(scope="stationary camera; no motor sink", frames=len(total), seconds=seconds,
                policy=sources, model_policy_ms=summary(inference), processing_ms=summary(total),
                capture_to_result_ms=summary(latency), over_200_ms=sum(t >= 200 for t in latency),
                observation=observer.report())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "replay", "camera"))
    parser.add_argument("--seconds", type=int, default=5, choices=range(2, 16))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    out = Path.cwd()
    runtime = out.parent / "jetson9d"
    model = VisualModel(out, runtime)
    head = Scorer(out / "scorer.npz")
    result = dict(reference=reference(model, head, out, runtime), mode=args.mode)
    if args.mode == "replay":
        result.update(recorded(model, runtime))
    if args.mode == "camera":
        result.update(camera(model, head, args.seconds))
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
