"""Index one JSONL log in memory. Leave pixels in the archive until iteration."""

import gzip
import json
import math
import os
from pathlib import Path

from ._images import Images

IMAGE_KINDS = ("frame", "post_stop_frame")
MOTOR_REQUIRED = ("seq", "action", "left_pwm", "right_pwm")


def _entry(root, key):
    with (root / "index.json").open(encoding="utf-8-sig") as stream:
        entries = json.load(stream)["sessions"]
    matches = [s for s in entries if key in (s["session_key"], s.get("run_id"))]
    if len(matches) != 1:
        raise KeyError(f"Expected one session for {key!r}, found {len(matches)}")
    return matches[0]


def _log(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path.name}:{line_no}: {exc}") from exc
            if not isinstance(raw, dict):
                raise ValueError(f"{path.name}:{line_no}: expected a JSON object")
            yield line_no, raw


def _time(value):
    if type(value) in (int, float) and math.isfinite(value):
        return value
    return None


def _record(key, line, raw):
    kind = raw.get("kind")
    mono = _time(raw.get("mono_s"))
    stamp = _time(raw.get("capture_mono_s")) if kind in IMAGE_KINDS else mono
    frame_id = raw.get("frame")
    if type(frame_id) is not int or frame_id < 0:
        frame_id = None
    missing = []
    if mono is None:
        missing.append("mono_s")
    if "frame" not in raw and kind in ("motor", "event"):
        missing.append("frame")

    row = dict(kind=kind, session_key=key, source_line=line, raw=raw,
               frame_id=frame_id, mono_s=mono, timeline_s=stamp)
    if kind in IMAGE_KINDS:
        if stamp is None:
            missing.append("capture_mono_s")
        if frame_id is None:
            missing.append("frame")
        obs = raw.get("track_observation")
        if not isinstance(obs, dict):
            obs = {}
        row.update(capture_mono_s=stamp, path_px=obs.get("path"), landmark=obs.get("landmark"))
        if kind == "frame":
            for field in ("path", "landmark"):
                if field not in obs:
                    missing.append(f"track_observation.{field}")
            for field in ("policy_pwm", "command_pwm", "command_sent_mono_s"):
                row[field] = raw.get(field)
                if field not in raw:
                    missing.append(field)
    elif kind == "motor":
        for field in (*MOTOR_REQUIRED, "reason", "deadline_mono_s", "capture_mono_s"):
            row[field] = raw.get(field)
            if field not in raw or (field in MOTOR_REQUIRED and row[field] is None):
                missing.append(field)
    elif kind == "event":
        for field in ("event", "event_mono_s", "cause"):
            row[field] = raw.get(field)
            if field not in raw:
                missing.append(field)
    row["missing_fields"] = tuple(missing)
    return row


class Session:
    """One recording. Treat entry, records (source order) and nested raw data as read-only."""

    def __init__(self, session_key, *, root=None):
        self.root = Path(root or os.environ.get("JETANK_HANDOFF") or ".").resolve()
        self.entry = _entry(self.root, session_key)
        self.key = self.entry["session_key"]
        self.records = [_record(self.key, line, raw)
                        for line, raw in _log(self.root / self.entry["log"])]
        # Python's stable sort preserves source_line for ties and undated rows.
        self._timeline = sorted(self.records, key=lambda r: (
            r["timeline_s"] is None, r["timeline_s"]))

    def iter_motors(self):
        for row in self._timeline:
            if row["kind"] == "motor":
                yield row.copy()

    def iter_events(self):
        events = [row for row in self._timeline if row["kind"] == "event"]
        if events:
            with Images(self) as images:
                for row in events:
                    yield images.event(row)

    def iter_frames(self):
        with Images(self) as images:
            for row in self._timeline:
                if row["kind"] == "frame":
                    yield images.frame(row)

    def iter_timeline(self):
        with Images(self) as images:
            for row in self._timeline:
                if row["kind"] in IMAGE_KINDS:
                    yield images.frame(row)
                elif row["kind"] == "event":
                    yield images.event(row)
                else:
                    yield row.copy()
