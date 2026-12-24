"""Compare the frozen models on appearance-only diagnostic interventions."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "virtual_track"))
from inference_worker import Predictor
from baseline_training.contract import file_hash


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probes", type=Path, default=ROOT / ".validation/adaptation_probes")
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = json.loads((args.probes / "probes.json").read_text(encoding="utf-8"))
    paths = {"baseline": ROOT / "mobilenetv2_tools/runs/real_baseline_20261114_02/export/jetank.onnx",
             "adapted": args.candidate.resolve()}
    predictions = {k: Predictor(p) for k, p in paths.items()}
    canvas = Image.new("RGB", (240 * len(source["records"]), 300), "#f3f5f8")
    draw = ImageDraw.Draw(canvas)
    for index, row in enumerate(source["records"]):
        with Image.open(ROOT / row["path"]) as opened:
            rgb = np.asarray(opened.convert("RGB"))
            canvas.paste(opened, (index * 240 + 8, 26))
        row["probabilities"] = {}
        for name, predictor in predictions.items():
            outputs, _ = predictor.predict(rgb)
            logits = outputs[0][0]
            exp = np.exp(logits - logits.max())
            row["probabilities"][name] = float(exp[0] / exp.sum())
        draw.text((index * 240 + 8, 5), row["name"], fill="#172536", font_size=15)
        draw.text((index * 240 + 8, 258), "blocked: %.3f -> %.3f" % tuple(row["probabilities"].values()), fill="#172536", font_size=15)
    source["model_hashes"] = {k: file_hash(p) for k, p in paths.items()}
    source["scope"] = "Development diagnosis only. No diagnostic image was added to training or heldout testing."
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(source, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    canvas.save(args.output.with_suffix(".png"))
    print(json.dumps({r["name"]: r["probabilities"] for r in source["records"]}, indent=2))


if __name__ == "__main__":
    main()
