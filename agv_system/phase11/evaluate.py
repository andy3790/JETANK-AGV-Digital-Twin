"""Compare the split V6 implementation with the supplied head and synthetic labels."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from agv_system.collision.evaluate import labelled
from agv_system.collision.model import load_experiment, PASSAGE
from agv_system.collision.samples import read_manifest, TEST
from .shadow import Scorer
from .stage import session, tensor


def evaluate(root, bundle):
    torch.set_num_threads(2)
    exp = load_experiment(root)
    source = root / PASSAGE / TEST
    rows = read_manifest(source, "test/", exp.spec, None)[0]["test"]
    core = session(bundle / "visual.onnx")
    head = Scorer(bundle / "scorer.npz")
    counts = {k: Counter() for k in head.names}
    largest = 0.
    for bgr, ego, target, _ in labelled(source, rows):
        # The labels are only accessed after both networks have made predictions.
        original = exp.predict(bgr, speed_mps=ego[0], yaw_rate_rps=ego[1])
        route, turn, visual = core.run(["route_logits", "steering", "visual"], {"image": tensor(bgr)})
        logits = head.logits(visual, ego)
        states = head.states(logits)
        np.testing.assert_array_equal(head.motions(ego), original["motions"][0])
        np.testing.assert_allclose(route, original["route_logits"], atol=.0003, rtol=.0003)
        np.testing.assert_allclose(turn, original["steering"], atol=.00001, rtol=.00001)
        np.testing.assert_allclose(logits, original["collision_logits"][0], atol=.002, rtol=0)
        np.testing.assert_array_equal(states, original["states"][0])
        largest = max(largest, float(np.abs(logits - original["collision_logits"][0]).max()))
        for key, truth, predicted in zip(head.names, target, states, strict=True):
            if truth >= 0:
                counts[key][exp.spec["states"][truth] + "_as_" + predicted] += 1
    if len(rows) != 615:
        raise ValueError("incomplete comparison set")
    total = sum(counts.values(), Counter())
    blocked = sum(n for k, n in total.items() if k.startswith("blocked_as_"))
    return dict(scope="V6 comparison_data synthetic test", conditions=len(rows),
                head="JETANK_Collision_Passage_V6/collision_head.zip", compared=len(rows)*16,
                max_logit_error=largest, state_mismatch=0, blocked=blocked,
                blocked_as_clear=total["blocked_as_clear"], by_candidate=counts, total=total,
                motion_authorized=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "bundle", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    data = evaluate(a.root, a.bundle)
    with a.out.open("x", encoding="utf8") as f:
        json.dump(data, f, allow_nan=False, indent=2)
    print({k: v for k, v in data.items() if k != "by_candidate"})
