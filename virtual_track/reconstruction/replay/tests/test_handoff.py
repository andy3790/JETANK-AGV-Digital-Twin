"""Opt-in checks against the original 2026-11-27 recording bundle."""

import csv
import gzip
import json
import os
import unittest
from pathlib import Path
from zipfile import ZipFile

from virtual_track.reconstruction import replay


LATEST = {"e70c5bbb": 1164, "f28c3539": 1037, "1c1de966": 48,
          "99dbb124": 1288, "e2bc4744": 433, "a0a1856c": 391}


@unittest.skipUnless(os.getenv("JETANK_HANDOFF"), "set JETANK_HANDOFF to the original bundle")
class HandoffTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(os.environ["JETANK_HANDOFF"])
        with (cls.root / "sessions.csv").open(encoding="utf-8-sig", newline="") as stream:
            cls.catalog = {r["session_key"]: r for r in csv.DictReader(stream)}

    def test_catalog(self):
        index = json.loads((self.root / "index.json").read_text("utf-8-sig"))
        self.assertEqual(len(index["sessions"]), 23)
        self.assertCountEqual([s["session_key"] for s in index["sessions"]], list(self.catalog))
        for entry in index["sessions"]:
            key = entry["session_key"]
            for field in ("version", "run_id", "log", "frame_archive"):
                self.assertEqual(self.catalog[key][field], entry[field] or "", (key, field))
        latest = {k for k, s in self.catalog.items() if s["version"] == "12_rejoin_priority"}
        self.assertEqual(latest, set(LATEST))

    def check_recording(self, key, count):
        entry = self.catalog[key]
        with gzip.open(self.root / entry["log"], "rt", encoding="utf-8-sig") as stream:
            original = {i: json.loads(line) for i, line in enumerate(stream, 1) if line.strip()}
        frames = [r for r in original.values() if r["kind"] == "frame"]
        self.assertEqual(len(frames), count)
        with ZipFile(self.root / entry["frame_archive"]) as z:
            manifest = json.loads(z.read("manifest.json"))
            self.assertEqual(manifest["run_id"], entry["run_id"])
            self.assertCountEqual([n for n in z.namelist() if n.endswith(".png")],
                                  [m["image"] for m in manifest["frames"]])
        metadata = {m["frame"]: m for m in manifest["frames"]}
        self.assertEqual(len(metadata), count)
        self.assertCountEqual([f["frame"] for f in frames], list(metadata))
        session = replay.Session(key)
        self.assertEqual([r["raw"] for r in session.iter_motors()],
                         [r for r in original.values() if r["kind"] == "motor"])
        self.assertEqual([r["raw"] for r in session.iter_events()],
                         [r for r in original.values() if r["kind"] == "event"])
        stamps = []
        previous = float("-inf")
        for row in session.iter_timeline():
            raw = original.pop(row["source_line"])
            self.assertEqual(row["raw"], raw)
            self.assertGreaterEqual(row["timeline_s"], previous)
            previous = row["timeline_s"]
            if row["kind"] != "frame":
                self.assertEqual(row["timeline_s"], raw["mono_s"])
                continue
            meta = metadata.pop(row["frame_id"])
            self.assertEqual(row["image_name"], meta["image"])
            self.assertEqual(row["timeline_s"], meta["capture_mono_s"])
            self.assertEqual(row["capture_mono_s"], raw["capture_mono_s"])
            self.assertEqual(row["path_px"], raw["track_observation"]["path"])
            self.assertEqual(row["landmark"], raw["track_observation"].get("landmark"))
            self.assertTrue(row["valid"], (key, row["source_line"], row["reason"]))
            self.assertEqual(row["bgr"].shape, (224, 224, 3))
            self.assertEqual(row["bgr"].dtype.name, "uint8")
            rgb = row["bgr"][::8, ::8, ::-1].mean(axis=(0, 1)).tolist()
            self.assertEqual(rgb, raw["sampled_image"]["mean_rgb"])
            stamps.append(row["capture_mono_s"])
        self.assertFalse(original)
        self.assertFalse(metadata)
        self.assertEqual(stamps, [r["capture_mono_s"] for r in frames])
        return len(stamps), stamps[-1] - stamps[0]

    def test_latest_six(self):
        results = [self.check_recording(k, n) for k, n in LATEST.items()]
        self.assertEqual(sum(n for n, _ in results), 4361)
        self.assertAlmostEqual(sum(t for _, t in results), 209.85, places=2)

    def test_earlier_version_separately(self):
        self.assertEqual(self.catalog["fa78eaa6"]["version"], "04_drive_steering")
        self.check_recording("fa78eaa6", 2240)

    def test_post_stop_boundaries(self):
        for key, gap, missing_png in (("90be1c8f", 710, 607), ("60a351bb", 1445, 0)):
            with self.subTest(key=key):
                report = replay.audit(key, root=self.root)
                self.assertEqual(report["frame_id"]["gaps"], 0)
                self.assertEqual(report["all_frame_id"]["gaps"], 1)
                self.assertEqual(report["all_frame_id"]["gap_ranges"], [[gap, gap]])
                self.assertEqual(report["images"]["missing_png"], missing_png)

    def test_track_lost_clip_metadata(self):
        key = "1c1de966"
        with ZipFile(self.root / self.catalog[key]["frame_archive"]) as archive:
            manifest = json.loads(archive.read("manifest.json"))
        clip, = manifest["events"]
        event, = replay.iter_events(key, root=self.root)
        self.assertEqual(event["manifest_event"], clip)
        self.assertEqual(event["frames"], list(range(1, 49)))
        self.assertIs(event["truncated_before"], True)
        self.assertIs(event["truncated_after"], True)
        self.assertEqual(event["dropped_frame_ranges"], manifest["dropped_frame_ranges"])
        images = replay.audit(key, root=self.root)["images"]
        self.assertEqual(images["manifest_events"], manifest["events"])
        self.assertEqual(images["dropped_frame_ranges"], manifest["dropped_frame_ranges"])
