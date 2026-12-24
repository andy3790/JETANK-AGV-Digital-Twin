"""Join JSONL frame IDs to the handoff ZIP without extracting any files."""

import json
import zlib
from collections import Counter
from zipfile import BadZipFile, ZipFile


_READ_ERRORS = (OSError, EOFError, BadZipFile, RuntimeError, zlib.error)
_CLIP_FIELDS = ("frames", "truncated_before", "truncated_after")


def _event_key(event):
    return json.dumps({k: v for k, v in event.items() if k not in _CLIP_FIELDS}, sort_keys=True)


def image_name(uid):
    return f"frames/{uid:08d}.png"


def _decode(data):
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        return None, "not_png"
    # Some decoders return pixels even if the final IEND chunk was truncated.
    if not data.endswith(b"\x00\x00\x00\x00IEND\xae\x42\x60\x82"):
        return None, "png_truncated_or_bad_end"
    import cv2
    import numpy as np

    try:
        bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    except cv2.error:
        return None, "png_decode_error"
    if bgr is None:
        return None, "png_decode_error"
    if bgr.shape != (224, 224, 3) or bgr.dtype != np.uint8:
        return None, "wrong_image_format"
    return bgr, None


class Images:
    """A ZIP directory and optional manifest for one iteration."""

    def __init__(self, session):
        self.entry = session.entry
        self.root = session.root
        self.archive = None
        self.error = None
        self.names = Counter()
        self.manifest = None
        self.manifest_error = None
        self.metadata = {}
        self.duplicates = set()
        self.events = {}

    def __enter__(self):
        path = self.entry.get("frame_archive")
        if not path:
            self.error = "no_archive_listed"
            return self
        try:
            self.archive = ZipFile(self.root / path)
        except FileNotFoundError:
            self.error = "archive_missing"
            return self
        except _READ_ERRORS:
            self.error = "archive_unreadable"
            return self
        self.names.update(n for n in self.archive.namelist() if n.endswith(".png"))
        try:
            manifest = json.loads(self.archive.read("manifest.json"))
            if not isinstance(manifest, dict):
                raise ValueError
            if self.entry.get("run_id") and manifest.get("run_id") != self.entry["run_id"]:
                self.manifest_error = self.error = "manifest_run_mismatch"
                return self
            if not isinstance(manifest.get("frames"), list):
                raise ValueError
            events = manifest.get("events", [])
            if not isinstance(events, list) or any(not isinstance(event, dict) for event in events):
                raise ValueError
            for item in manifest["frames"]:
                if not isinstance(item, dict) or type(item.get("frame")) is not int:
                    raise ValueError
                uid = item["frame"]
                if uid in self.metadata:
                    self.duplicates.add(uid)
                self.metadata[uid] = item
            for event in events:
                self.events.setdefault(_event_key(event), []).append(event)
            self.manifest = manifest
        except KeyError:
            # The original .zip.partial has indexed PNGs but no manifest.
            self.manifest_error = "manifest_missing"
        except (*_READ_ERRORS, ValueError):
            self.manifest_error = self.error = "manifest_unreadable"
            self.metadata.clear()
            self.duplicates.clear()
        return self

    def event(self, row):
        matches = self.events.get(_event_key(row["raw"]), [])
        event = matches[0] if len(matches) == 1 else None
        return dict(row, manifest_event=event,
                    dropped_frame_ranges=(self.manifest or {}).get("dropped_frame_ranges"),
                    **{field: (event or {}).get(field) for field in _CLIP_FIELDS})

    def __exit__(self, *exc):
        if self.archive:
            self.archive.close()

    def _check(self, row, name):
        uid = row["frame_id"]
        if uid is None:
            return "missing_frame_id"
        if self.error:
            return self.error
        if self.names[name] == 0:
            return "png_missing"
        if self.names[name] > 1:
            return "duplicate_png"
        if uid in self.duplicates:
            return "duplicate_manifest_frame"
        meta = self.metadata.get(uid)
        if meta is not None:
            if meta.get("image", name) != name:
                return "manifest_name_mismatch"
            for field in ("capture_mono_s", "camera_pts_ns"):
                if field in meta and field in row["raw"] and meta[field] != row["raw"][field]:
                    return f"manifest_{field}_mismatch"
        return None

    def frame(self, row):
        uid = row["frame_id"]
        name = image_name(uid) if uid is not None else None
        error = self._check(row, name)
        bgr = None
        if error is None:
            try:
                data = self.archive.read(name)
            except _READ_ERRORS:
                error = "png_read_error"
            else:
                bgr, error = _decode(data)
        reason = error or ("missing_capture_mono_s" if row["capture_mono_s"] is None else None)
        return dict(row, image_name=name, bgr=bgr, valid=reason is None, reason=reason)
