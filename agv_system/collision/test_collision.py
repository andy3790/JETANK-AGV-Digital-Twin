"""Unit and pinned integration checks. Read the original files, mutate in memory only."""
from copy import deepcopy
from io import BytesIO
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import torch

from mobilenetv2_tools.jetank_ml.common import contract, read_json
from mobilenetv2_tools.jetank_ml.model import state_hash
from .evaluate import compare, count_blocks, score
from .model import (Combined, LATEST, PASSAGE, TREE, decisions, load_experiment,
                    load_head, road_classes)
from .samples import Sample, check_disjoint


class ContractTests(unittest.TestCase):
    spec = contract(TREE / "mobilenetv2_tools/configs/contract_motion_v6.json")

    def test_mask_threshold_and_unknown_are_distinct(self):
        # Low-confidence clear, blocked, accepted clear, unknown, then masked candidates.
        logits = np.full((1, 16, 3), -10.)
        logits[0, :4] = np.log([[.85, .12, .03], [.05, .94, .01], [.95, .04, .01], [.1, .1, .8]])
        target = np.array([[0, 0, 1, 2] + [-1] * 12])
        self.assertEqual(decisions(logits, self.spec)[0, :4].tolist(), ["unknown", "blocked", "clear", "unknown"])
        result = score(target, logits, self.spec)
        self.assertEqual(result["missed"], [1, 1])
        self.assertEqual(result["false_stop"], [2, 2])
        self.assertEqual(result["decision_unknown"], [2, 4])
        self.assertEqual(result["argmax_unknown"], [1, 4])
        self.assertEqual(result["truth_unknown"], [1, 4])
        self.assertEqual(result["masked"], [12, 16])

    def test_nonfinite_and_wrong_shape(self):
        for value in (np.full((1, 16, 3), np.nan), np.ones((1, 3, 16))):
            with self.assertRaises(ValueError):
                decisions(value, self.spec)

    def test_overlap_by_content_or_session(self):
        train = Sample("a", "s1", "sha1", (0., 0.), np.array([0]))
        for session, fingerprint in [("s1", "sha2"), ("s2", "sha1")]:
            other = Sample("b", session, fingerprint, (.08, 0.), np.array([1]))
            with self.assertRaisesRegex(ValueError, "overlaps"):
                check_disjoint(dict(train=[train], test=[other]))

    def test_drift_is_counted(self):
        errors = {}
        compare(errors, "check", [np.array([[0.]])], [np.array([[.1]])], ["steering"])
        self.assertEqual(errors["check"]["steering"]["outside_tolerance"], 1)


@unittest.skipUnless(os.getenv("JETANK_ROOT"), "requires the external R12/V6 assets under JETANK_ROOT")
class PinnedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.exp = load_experiment(Path(os.environ["JETANK_ROOT"]))
        cls.lock = read_json(TREE / "team_tools/reference/release.json")
        with np.load(cls.exp.root / LATEST / "runtime/reference.npz") as ref:
            cls.frame = ref["bgr"][0]
        with ZipFile(cls.exp.root / PASSAGE / "collision_head.zip") as archive:
            cls.raw = archive.read("head.pt")
            cls.meta = json.loads(archive.read("delivery.json"))

    def test_wrong_delivery_is_rejected(self):
        for field, value in [("task", "road"), ("epoch", 5), ("head_file_sha256", "wrong"),
                             ("contract_hash", "wrong"), ("backbone_hash", "wrong"), ("head_hash", "wrong"),
                             ("release_id", "wrong"), ("head.pt", b"invalid")]:
            with self.subTest(field=field):
                archive = BytesIO()
                with ZipFile(archive, "w") as z:
                    z.writestr("head.pt", value if field == "head.pt" else self.raw)
                    z.writestr("delivery.json", json.dumps(self.meta if field == "head.pt"
                                                           else {**self.meta, field: value}))
                with self.assertRaises(ValueError):
                    load_head(archive, self.exp.spec, self.lock, deepcopy(self.exp.collision.head))

    def test_incomplete_state_cannot_pass_strict_load(self):
        partial = dict(self.exp.collision.head.state_dict())
        del partial["scorer.2.bias"]
        with patch("agv_system.collision.model._read_delivery", return_value=(partial, self.meta)):
            with self.assertRaisesRegex(RuntimeError, "scorer.2.bias"):
                load_head(self.exp.root / PASSAGE / "collision_head.zip",
                          self.exp.spec, self.lock, deepcopy(self.exp.collision.head))

    def test_modified_bn_buffer_prevents_sharing(self):
        road = deepcopy(self.exp.road)
        road.features[0][1].running_mean[0] += 1
        with self.assertRaisesRegex(ValueError, "blocks"):
            Combined(road, self.exp.collision)

    def test_no_implicit_speed_or_privileged_inputs(self):
        predict = self.exp.predict
        for kwargs in [{}, dict(pwm=.15), dict(speed_mps=.1, yaw_rate_rps=0., labels=[])]:
            with self.assertRaises(TypeError):
                predict(self.frame, **kwargs)
        for bad, speed in [(self.frame[:-1], 0.), (self.frame.astype(float), 0.),
                           (self.frame, np.nan), (self.frame, .4)]:
            with self.assertRaises(ValueError):
                predict(bad, speed_mps=speed, yaw_rate_rps=0.)

    @torch.inference_mode()
    def test_strict_shared_forward_and_motion_conditioning(self):
        exp = self.exp
        net = exp.combined
        self.assertFalse(any(m.training for m in net.modules()))
        self.assertFalse(any(p.requires_grad for p in net.parameters()))
        self.assertEqual(state_hash(net.head.state_dict()), self.meta["head_hash"])
        x, m = exp.inputs(self.frame, speed_mps=.08, yaw_rate_rps=.6)
        np.testing.assert_array_equal(x.numpy(), road_classes()[2](self.frame[None, :, :, ::-1]))
        self.assertEqual(count_blocks(net, (x, m)), [1] * 19)
        other = exp.inputs(self.frame, speed_mps=.16, yaw_rate_rps=0.)[1]
        x, m = x.repeat(2, 1, 1, 1), torch.cat((m, other))
        self.assertEqual(tuple(m.shape), (2, 16, 5))
        route, turn, logits = net(x, m)
        self.assertEqual(tuple(logits.shape), (2, 16, 3))
        self.assertFalse(torch.equal(logits[0], logits[1]))
        self.assertFalse(torch.equal(logits[0, 0], logits[0, 1]))
        self.assertTrue(torch.equal(logits, exp.collision(x, m)))
        for a, b in zip((route, turn), exp.road(x)):
            self.assertTrue(torch.equal(a, b))
            self.assertTrue(torch.equal(a[0], a[1]))
        result = exp.predict(self.frame, speed_mps=.08, yaw_rate_rps=.6)
        self.assertEqual(result["states"].shape, (1, 16))
