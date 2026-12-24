"""An offscreen PC check with no model, sample data or device requirements."""
import os
from pathlib import Path
import sys

os.environ["QT_QPA_PLATFORM"] = "offscreen"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
import PySide6
from PySide6.QtGui import QFontMetrics, QImage, QPainter, QTextLayout
from PySide6.QtWidgets import QApplication
from agv_system.panel_preview.console import load_fonts
from agv_system.panel_preview.paint import font
from virtual_track.reconstruction.geometry._projection import pixels_to_body


def main():
    app = QApplication([])
    load_fonts()
    face = font(24, True)
    label = "작업 구역 이동 정지"
    metrics = QFontMetrics(face)
    # Check the shaped glyphs including Qt fallbacks, not only the primary font.
    layout = QTextLayout(label, face)
    layout.beginLayout()
    layout.createLine()
    layout.endLayout()
    runs = layout.glyphRuns()
    glyphs = [g for run in runs for g in run.glyphIndexes()]
    if not glyphs or 0 in glyphs or not all(run.rawFont().isValid() for run in runs):
        raise SystemExit("Korean font missing. Install Malgun Gothic or Noto Sans KR.")
    for width, height in ((800, 480), (1120, 672)):
        image = QImage(width, height, QImage.Format_RGB32)
        image.fill(0xffffffff)
        with QPainter(image) as painter:
            painter.setFont(face)
            painter.drawText(20, 50, label)
        ink = any(image.pixel(x, y) != 0xffffffff for y in range(15, 61)
                  for x in range(20, width - 20))
        if not ink or metrics.horizontalAdvance(label) + 40 > width:
            raise SystemExit("Offscreen label does not fit")
    _, valid = pixels_to_body(np.array([[112., 155.]]))
    if not valid.all():
        raise SystemExit("Invalid camera projection")
    print("OK", sys.version.split()[0], "Qt", PySide6.__version__, "OpenCV", cv2.__version__,
          "NumPy", np.__version__, "Korean 800x480 / 1120x672", app.platformName())


if __name__ == "__main__":
    main()
