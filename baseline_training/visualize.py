"""Render held-out predictions as a diagnostic figure; originals stay untouched."""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw

from .data import ROOT


def render(run):
    result = json.loads((run / "results.json").read_text(encoding="utf-8"))
    for task, report in result["tasks"].items():
        predictions = report["test_predictions"]
        width, cell, header = 1200, 240, 68
        canvas = Image.new("RGB", (width, header + ((len(predictions) + 4) // 5) * 268), "#f3f5f8")
        draw = ImageDraw.Draw(canvas)
        title = ("Road / held-out photos: green target, red prediction | x MAE %.1f px" % report["test"]["x_mae_pixels"]
                 if task == "road" else "Collision / held-out photos | accuracy %.0f%%" % (report["test"]["accuracy"] * 100))
        draw.text((16, 15), title, fill="#172536", font_size=20)
        draw.text((16, 43), "Same collection session; these are image metrics, not driving success.", fill="#445465", font_size=16)
        for i, prediction in enumerate(predictions):
            x, y = (i % 5) * cell + 8, (i // 5) * 268 + header
            with Image.open(ROOT / prediction["path"]) as source:
                canvas.paste(source.convert("RGB"), (x, y))
            if task == "road":
                for point, color in ((prediction["target_xy"], "lime"), (prediction["predicted_xy"], "red")):
                    px, py = x + (point[0] + 1) * 112, y + (point[1] + 1) * 112
                    draw.ellipse((px - 5, py - 5, px + 5, py + 5), outline=color, width=2)
                    draw.line((px - 9, py, px + 9, py), fill=color, width=1)
                label = "#%02d  x error %.1f px" % (i + 1, prediction["x_error_pixels"])
            else:
                names = ["blocked", "free"]
                label = "%s -> %s  p(block)=%.2f" % (names[prediction["target"]], names[prediction["predicted"]], prediction["blocked_probability"])
            draw.text((x, y + 232), label, fill="#172536", font_size=14)
        canvas.save(run / (task + "_holdout.png"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    render(parser.parse_args().run.resolve())
