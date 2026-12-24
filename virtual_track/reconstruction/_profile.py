"""Paths shared by projection, odometry, evaluation and recorded trial metadata."""
from pathlib import Path

TRACK = Path(__file__).resolve().parents[1]
# The Blender default has different camera geometry. Never fall back to it.
CAMERA_CONFIG = TRACK / "profiles" / "reconstruction_field.json"
DRIVE_CONFIG = TRACK / "profiles" / "field_drive_v3.json"
