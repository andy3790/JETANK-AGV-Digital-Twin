"""Synthetic recordings, kept separate from the read-only handoff checks."""

import gzip
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import cv2
import numpy as np

from virtual_track.reconstruction import replay
from virtual_track.reconstruction.replay.__main__ import main


def frame(uid, t):
    return dict(kind="frame", frame=uid, capture_mono_s=t, mono_s=t + 0.02,
                track_observation={"path": [[12.5, 200]], "landmark": None},
                policy_pwm=[0.1245678, -0.01], command_pwm=[0.124568, -0.01],
                command_sent_mono_s=t + 0.04)


def motor(seq, t, action="set_motors_returned", reason="fresh_command"):
    left, right = (0.124568, -0.01) if action == "set_motors_returned" else (0, 0)
    return dict(kind="motor", seq=seq, mono_s=t, action=action, reason=reason, frame=7,
                left_pwm=left, right_pwm=right, capture_mono_s=1, deadline_mono_s=1.2)


def png(color=(11, 22, 33), size=224):
    ok, encoded = cv2.imencode(".png", np.full((size, size, 3), color, np.uint8))
    assert ok
    return encoded.tobytes()


class ReplayTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.archive = self.root / "test.zip.partial"
        self.entry = dict(session_key="short", run_id="full", log="rows.jsonl.gz",
                          frame_archive=self.archive.name, version="fixture")

    def write(self, records, members=(), manifest=None):
        (self.root / "index.json").write_text(json.dumps({"sessions": [self.entry]}), "utf-8")
        path = self.root / self.entry["log"]
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "wt", encoding="utf-8-sig") as stream:
            stream.write("\n")
            for row in records:
                stream.write(json.dumps(row) + "\n")
        if self.entry["frame_archive"]:
            with ZipFile(self.archive, "w") as z:
                for uid, data in members:
                    z.writestr(f"frames/{uid:08d}.png", data)
                if manifest is not None:
                    z.writestr("manifest.json", json.dumps(manifest))

    def test_timeline_preserves_source_order_and_distinct_clocks(self):
        event = dict(kind="event", event="command_stop", event_mono_s=1,
                     mono_s=1.23, frame=7, cause="track_lost", extra={"test": True})
        rows = [dict(kind="header", mono_s=0), motor(1, 1.05), frame(7, 1), event,
                motor(2, 1.23, "stop_returned", "lease_expired"),
                motor(3, 1.25, "already_stopped", "zero_command"),
                dict(kind="post_stop_frame", frame=9, capture_mono_s=2, mono_s=2.1),
                dict(kind="end", mono_s=3)]
        self.write(rows, [(9, png()), (7, png((20, 30, 40)))])
        with patch.dict(os.environ, JETANK_HANDOFF=str(self.root)):
            timeline = list(replay.iter_timeline("full"))
            self.assertEqual([r["source_line"] for r in timeline], [2, 4, 3, 5, 6, 7, 8, 9])
            self.assertEqual([r["raw"] for r in sorted(timeline, key=lambda x: x["source_line"])], rows)
            f, = replay.iter_frames("short")
            self.assertEqual(f["session_key"], "short")
            self.assertEqual(f["bgr"][0, 0].tolist(), [20, 30, 40])
            self.assertEqual(f["path_px"], [[12.5, 200]])
            self.assertEqual(f["missing_fields"], ())
            self.assertEqual(f["policy_pwm"], [0.1245678, -0.01])
            self.assertEqual(f["command_pwm"], [0.124568, -0.01])
            self.assertEqual(f["command_sent_mono_s"], 1.04)
            sent, expired, stopped = replay.iter_motors("short")
            self.assertEqual(sent["right_pwm"], -0.01)
            self.assertEqual(expired["mono_s"], 1.23)
            self.assertEqual(expired["deadline_mono_s"], 1.2)
            self.assertEqual(expired["reason"], "lease_expired")
            self.assertEqual((expired["left_pwm"], expired["right_pwm"]), (0, 0))
            self.assertEqual(stopped["action"], "already_stopped")
            self.assertEqual(next(replay.iter_events("short"))["raw"], event)
            self.assertTrue(timeline[-2]["valid"])

    def test_lazy_archive_and_cli_limit(self):
        self.write([frame(1, 1), motor(1, 1.1), frame(2, 2)], [(1, png()), (2, png())])
        with patch.object(ZipFile, "__init__", side_effect=AssertionError("unexpected ZIP open")):
            self.assertEqual(len(list(replay.iter_motors("short", root=self.root))), 1)
            self.assertEqual(list(replay.iter_events("short", root=self.root)), [])
        out = io.StringIO()
        with patch("sys.argv", ["replay", "--root", str(self.root), "play", "short", "--limit", "1"]), \
                patch.object(cv2, "imdecode", wraps=cv2.imdecode) as decode, redirect_stdout(out):
            main()
            self.assertEqual(decode.call_count, 1)
        self.assertEqual(len(json.loads(out.getvalue())["bgr_sha256"]), 64)

    def test_missing_corrupt_and_wrong_size_do_not_shift_next_frame(self):
        self.write([frame(i, i) for i in range(1, 6)],
                   [(1, b"broken"), (3, png()[:-1]), (4, png(size=112)), (5, png())])
        frames = list(replay.iter_frames("short", root=self.root))
        reasons = ["not_png", "png_missing", "png_truncated_or_bad_end", "wrong_image_format"]
        self.assertEqual([r["reason"] for r in frames], reasons + [None])
        for row in frames[:-1]:
            self.assertFalse(row["valid"])
            self.assertIsNone(row["bgr"])
        self.assertTrue(frames[-1]["valid"])
        self.assertEqual(frames[-1]["frame_id"], 5)
        report = replay.audit("short", root=self.root)
        self.assertEqual(report["images"]["invalid"], dict.fromkeys(reasons, 1))
        self.assertEqual(report["images"]["manifest_error"], "manifest_missing")

    def test_missing_archive_and_legacy_metadata(self):
        self.entry.update(frame_archive=None, log="old.jsonl")
        self.write([dict(kind="frame", frame=495, mono_s=6, capture_mono_s=5,
                         points_px=[[1, 2]])])
        f, = replay.iter_frames("short", root=self.root)
        self.assertFalse(f["valid"])
        self.assertIsNone(f["bgr"])
        self.assertIsNone(f["path_px"])
        self.assertIn("track_observation.path", f["missing_fields"])
        self.assertEqual(f["reason"], "no_archive_listed")
        report = replay.audit("short", root=self.root)
        self.assertEqual(report["frame_id"]["gaps"], 0)
        self.assertEqual(report["missing_landmark"], {"no_observation": 1})
        with self.assertRaises(KeyError):
            replay.Session("unknown", root=self.root)

    def test_decode_failure_and_sample_mismatch_are_distinct(self):
        second = frame(2, 2)
        second["sampled_image"] = {"mean_rgb": [99, 99, 99]}
        self.write([frame(1, 1), second], [(1, png()), (2, png())])
        bgr = np.full((224, 224, 3), (11, 22, 33), np.uint8)
        with patch.object(cv2, "imdecode", side_effect=[None, bgr]):
            report = replay.audit("short", root=self.root)["images"]
        self.assertEqual(report["invalid"], {"png_decode_error": 1})
        self.assertEqual(report["sampled_rgb"], {"mismatch": 1})

    def test_missing_capture_is_not_replaced_by_log_time(self):
        self.write([dict(kind="frame", frame=1, mono_s=5), frame(2, 6)],
                   [(1, png()), (2, png())])
        first, undated = replay.iter_frames("short", root=self.root)
        self.assertEqual(first["frame_id"], 2)
        self.assertIsNone(undated["timeline_s"])
        self.assertIsNone(undated["capture_mono_s"])
        self.assertFalse(undated["valid"])
        self.assertEqual(undated["reason"], "missing_capture_mono_s")

    def test_duplicate_out_of_order_missing_and_null_fields(self):
        self.entry["frame_archive"] = None
        lost = frame(4, 1)
        lost["track_observation"] = dict(path=[], reason="track_lost")
        event = dict(kind="event", event="stop", mono_s=1)
        self.write([frame(7, 2), lost, lost, dict(kind="frame", mono_s=4),
                    motor(4, 4), motor(1, 1), motor(1, 1), dict(kind="motor"), event, event])
        report = replay.audit("short", root=self.root)
        for key in ("frame_id", "motor_seq"):
            self.assertEqual(report[key]["gaps"], 2)
        for key in ("capture_mono_s", "frame_id", "motor_seq", "motor_mono_s"):
            for issue in ("absent", "backwards", "duplicates"):
                self.assertEqual(report[key][issue], 1)
        self.assertEqual(report["duplicate_events"], 1)
        self.assertEqual(report["missing_landmark"], {"track_lost": 2, "no_observation": 1})
        self.assertEqual(report["missing_fields"]["motor.left_pwm"], 1)
        self.assertIsNone(list(replay.iter_motors("short", root=self.root))[-1]["mono_s"])
        self.assertEqual([r["frame_id"] for r in replay.iter_frames("short", root=self.root)],
                         [4, 4, 7, None])

    def test_zip_ambiguity_and_manifest_conflicts(self):
        manifest = dict(run_id="full", frames=[
            dict(frame=2, image="frames/00000003.png"), dict(frame=3, capture_mono_s=9),
            dict(frame=4), dict(frame=4)])
        with self.assertWarns(UserWarning):
            self.write([frame(i, i) for i in range(1, 5)],
                       [(i, png()) for i in (1, 1, 2, 3, 4, 5)], manifest)
        report = replay.audit("short", root=self.root)["images"]
        self.assertEqual(report["orphan_png"], 1)
        self.assertEqual(report["invalid"], dict(duplicate_png=1, manifest_name_mismatch=1,
                         manifest_capture_mono_s_mismatch=1, duplicate_manifest_frame=1))
        self.write([frame(1, 1)], [(1, png())], dict(run_id="other", frames=[]))
        self.assertEqual(next(replay.iter_frames("short", root=self.root))["reason"],
                         "manifest_run_mismatch")

    def test_unreadable_or_missing_zip_keeps_log(self):
        self.write([frame(1, 1), frame(2, 2)])
        self.archive.write_bytes(b"bad zip")
        for error in ("archive_unreadable", "archive_missing"):
            self.assertEqual(replay.audit("short", root=self.root)["images"]["invalid"], {error: 2})
            if self.archive.exists():
                self.archive.unlink()

    def test_run_mismatch_precedes_frame_validation_and_corrupt_manifest_blocks_fallback(self):
        for run_id, reason in (("other", "manifest_run_mismatch"), ("full", "manifest_unreadable")):
            with self.subTest(run_id=run_id):
                self.write([frame(1, 1)], [(1, png())],
                           dict(run_id=run_id, frames=[{"frame": 1}, None]))
                row, = replay.iter_frames("short", root=self.root)
                self.assertEqual((row["valid"], row["bgr"], row["reason"]), (False, None, reason))
                images = replay.audit("short", root=self.root)["images"]
                self.assertEqual(images["manifest_error"], reason)
                self.assertEqual(images["invalid"], {reason: 1})
        self.write([frame(1, 1)], [(1, png())])
        self.assertTrue(next(replay.iter_frames("short", root=self.root))["valid"])

    def test_post_stop_sequence_gap_is_separate_from_missing_png(self):
        post_stop = dict(frame(3, 3), kind="post_stop_frame")
        self.write([frame(1, 1), post_stop, dict(post_stop, frame=4)], [(1, png()), (3, png())])
        report = replay.audit("short", root=self.root)
        self.assertEqual(report["frame_id"]["gaps"], 0)
        self.assertEqual(report["all_frame_id"]["gaps"], 1)
        self.assertEqual(report["all_frame_id"]["gap_ranges"], [[2, 2]])
        self.assertEqual(report["images"]["missing_png"], 1)
        self.assertEqual(report["images"]["invalid"], {"png_missing": 1})

    def test_event_clip_metadata_without_decoding_images(self):
        event = dict(kind="event", event="stop", mono_s=2, frame=1)
        unmatched = dict(event, mono_s=3)
        clip = dict(event, frames=[1], truncated_before=False, truncated_after=True)
        ranges = [[2, 3]]
        self.write([frame(1, 1), event, unmatched], [(1, png())],
                   dict(run_id="full", frames=[{"frame": 1}], events=[clip],
                        dropped_frame_ranges=ranges))
        with patch.object(cv2, "imdecode", side_effect=AssertionError("unexpected decode")):
            row, other = replay.iter_events("short", root=self.root)
        self.assertEqual(row["raw"], event)
        self.assertEqual(row["manifest_event"], clip)
        self.assertEqual(row["dropped_frame_ranges"], ranges)
        for field in ("frames", "truncated_before", "truncated_after"):
            self.assertEqual(row[field], clip[field])
            self.assertIsNone(other[field])
        self.assertIsNone(other["manifest_event"])
        self.assertEqual(list(replay.iter_timeline("short", root=self.root))[1], row)
        images = replay.audit("short", root=self.root)["images"]
        self.assertEqual(images["manifest_events"], [clip])
        self.assertEqual(images["dropped_frame_ranges"], ranges)
