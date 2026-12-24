"""Contract checks without requiring third-party weights or an ONNX installation."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from scripts.check_models import SIGNATURES, ROOT, compare, examples, signature
from team_tools.field_recordings import development_run_id


class AssetContracts(unittest.TestCase):
    def test_contract_matches_the_canonical_motion_definition(self):
        contract = json.loads((ROOT / SIGNATURES["contract"]).read_bytes())
        self.assertEqual(SIGNATURES["preprocess"]["mean"], contract["input"]["mean"])
        self.assertEqual(SIGNATURES["preprocess"]["std"], contract["input"]["std"])
        self.assertEqual(SIGNATURES["tensors"]["motions"],
                         [1, len(contract["motion"]["candidates"]), len(contract["motion"]["input_fields"])])
        self.assertEqual(SIGNATURES["tensors"]["collision_logits"], [1, 16, len(contract["states"])])
        self.assertNotIn("motions", SIGNATURES["graphs"]["road"]["inputs"])

    def test_wrong_shape_and_nonfinite_inputs_fail(self):
        image = SimpleNamespace(name="image", type="tensor(float)", shape=[1, 224, 224, 3])
        with self.assertRaises(ValueError):
            signature(SimpleNamespace(get_inputs=lambda: [image], get_outputs=lambda: []), "road")
        with self.assertRaises(ValueError):
            compare(np.array([np.nan]), np.array([np.nan]), .001)
        with TemporaryDirectory() as folder:
            path = Path(folder)
            np.savez(path / "reference.npz", bgr=[0], steering=[0], logits=[0])
            with self.assertRaises(ValueError):
                examples(path)

    def test_exclusions_require_a_unique_historical_run(self):
        with TemporaryDirectory() as folder, patch.dict(os.environ, JETANK_HANDOFF=folder):
            path = Path(folder) / "index.json"
            row = dict(version="lab", start_slider_pwm=.75, run_id="example")
            for entries in ([], [row, row], [dict(row, run_id=None)]):
                path.write_text(json.dumps(dict(sessions=entries)), encoding="utf8")
                with self.assertRaises(ValueError):
                    development_run_id("lab", .75)
            path.write_text(json.dumps(dict(sessions=[row, dict(row, start_slider_pwm=.77)])), encoding="utf8")
            self.assertEqual(development_run_id("lab", .75), "example")
