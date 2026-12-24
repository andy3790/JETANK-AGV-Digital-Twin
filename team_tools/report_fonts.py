"""Font path shared by standalone reports and module entry points."""
import os
from pathlib import Path


def malgun(bold=False):
    folder = os.getenv("JETANK_FONT_DIR") or Path(os.getenv("WINDIR", ".")) / "Fonts"
    return Path(folder) / ("malgunbd.ttf" if bold else "malgun.ttf")
