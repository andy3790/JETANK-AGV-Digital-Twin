"""Regression gates for the 8B measurements and the approved callback chain."""

from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import os
import sqlite3
import unittest
from unittest.mock import patch

from virtual_track.reconstruction.twin import core, test_7c
from virtual_track.reconstruction.twin.test_twin import network, sample, simulated_twin

from .metrics import distribution, write_json
from .sync import intervals, measure, recover_copy
from .video import summarize, synthetic, track


class Rehearsal(unittest.TestCase):
    def test_sub_tick_precision(self):
        frames = list(synthetic("textured"))[:2]
        stamps = [1_000_000_000, 1_000_150_000, 1_000_400_000,
                  1_001_000_000, 1_002_000_000, 1_005_000_000]
        with patch("agv_system.rehearsal.video.perf_counter_ns", side_effect=stamps):
            rows = track(frames, "live")
        self.assertEqual([r["process_ms"] for r in rows], [.15, 1])
        self.assertEqual([r["snapshot_ms"] for r in rows], [.4, 4])
        self.assertEqual(summarize(rows)["processing_ms"],
                         dict(n=2, median=.575, p95=1, max=1))
        events = [dict(name=name, run="A", ns=stamps[0]+delta) for name, delta in (
            ("end_request", 0), ("agv_end", 80_000), ("rpi_end", 350_000),
            ("gui_next", 500_000), ("agv_final_receipt", 2_400_000))]
        measured = intervals(events, "A", 8.5)["latency_ms"]
        self.assertEqual(list(measured.values()), [.08, .35, 2.4, .5])
        self.assertEqual(distribution(measured.values()), dict(n=4, median=.425, p95=2.4, max=2.4))

    def test_permanent_final_ack_and_copy_recovery(self):
        with TemporaryDirectory() as folder:
            source = Path(folder) / "failed"
            with self.assertRaisesRegex(AssertionError, "boundary still unobserved"):
                measure(source, timeout=.02, permanent=True)
            summary = json.loads((source / "summary.json").read_text(encoding="utf-8"))
            trace = json.loads((source / "timeline.json").read_text(encoding="utf-8"))
            self.assertIn("boundary still unobserved", trace["failure"])
            self.assertEqual(summary["unrecovered_count"], 1)
            self.assertEqual(summary["latency_ms"]["agv_final_receipt"]["n"], 2)
            normal, delayed, failed = summary["runs"]
            self.assertFalse(normal["unrecovered"] or delayed["unrecovered"])
            self.assertTrue(failed["next_allowed"] and failed["unrecovered"])
            self.assertIsNone(failed["latency_ms"]["agv_final_receipt"])
            self.assertEqual(failed["agv"]["confirmed_ranges"], [[1, 10]])
            self.assertEqual([r["seq"] for r in failed["pending"]], [11, 12, 13])
            with closing(sqlite3.connect((source / "AGVStore/spool.sqlite").as_uri() + "?mode=ro",
                                         uri=True)) as db:
                rows = db.execute("""SELECT item_id, seq FROM items JOIN outbox USING(item_id)
                    WHERE run_id=? AND confirmed IS NULL ORDER BY seq""", (failed["run"],))
                self.assertEqual(list(rows), [(r["item_id"], r["seq"]) for r in failed["pending"]])
            result = recover_copy(source, Path(folder) / "recovered")
            batch, = [r for r in result["batches"] if r["run"] == failed["run"]]
            self.assertEqual(batch["seq"], [r["seq"] for r in failed["pending"]])
            self.assertEqual(batch["already_stored"], batch["confirmed"])
            self.assertFalse(result["command_channel_opened"])
            cycles = trace["control"]
            self.assertEqual(sum(event[0] == "RUNNING" for cycle in cycles
                                 for event in cycle.get("events", [])), 3)

    def test_repeated_run_and_lost_ack(self):
        with TemporaryDirectory() as folder:
            out = Path(folder) / "runs"
            result = measure(out, timeout=.1)
            trace = json.loads((out / "timeline.json").read_text(encoding="utf-8"))
        self.assertEqual(result["latency_ms"]["gui_next"]["n"], 3)
        self.assertGreaterEqual(result["timeout_count"], 1)
        self.assertEqual(result["unrecovered_count"], 0)
        self.assertGreater(result["duplicate_delivery_count"], 0)
        normal, delayed, restart = result["runs"]
        self.assertGreaterEqual(delayed["latency_ms"]["gui_next"], 100)
        exits = [e for e in trace["events"] if e["name"] == "rpi_process_exited"]
        self.assertEqual([e["run"] for e in exits], [restart["run"]])
        self.assertGreater(restart["duplicate_deliveries"], 0)
        self.assertTrue(all(row["duplicate_rows"] == 0 and not row["missing_ranges"]
                            and row["next_allowed"] for row in (normal, delayed, restart)))

    def test_motion_and_link_loss(self):
        sparse = track(synthetic("sparse"), "live")
        textured = track(synthetic("textured"), "live")
        self.assertIn("no_motion_prior", summarize(sparse)["pose_reasons"])
        self.assertGreater(summarize(textured)["visible_count"], summarize(sparse)["visible_count"])
        for row in textured:
            if row["phase"] in {"frame_drop", "disconnect"}:
                self.assertFalse(row["displayed_pose"] or row["request_enabled"])
        self.assertTrue(textured[24]["scope_reset"] and textured[24]["displayed_pose"])

    def test_low_confidence_and_default_observed_gate(self):
        decisions = []
        packet = sample()
        network(packet)
        production = core.Twin(destination=decisions.append)
        self.assertTrue(production.receive(production.generation, 1, **packet))
        self.assertFalse(production.snapshot()["enabled"])

        twin = simulated_twin(decisions.append)
        weak = dict(session_key="r", frame_id=1, valid=True, confidence=.1)
        with patch.object(core, "estimate_poses", return_value=iter([weak])):
            self.assertFalse(twin.receive(twin.generation, 1, **packet))
        state = twin.snapshot()
        self.assertEqual(state["status"], "low_confidence")
        self.assertEqual(state["info"]["observed_pixels"], 0)
        self.assertIsNone(state["robot"])
        with self.assertRaises(PermissionError):
            twin.request("stop-B", state["context"])
        self.assertEqual(decisions, [])

class Approval(test_7c.Link):
    def test_continuous_request_loss_and_reselection(self):
        rows = []
        self.addCleanup(self._save_request_trace, rows)
        attempts = []
        with patch.object(self.panel, "request_from_twin",
                          wraps=self.panel.request_from_twin) as callback:
            self.start_pc()

            def step(name, *, stop=None, context=None, want=None):
                snap = self.snapshot()
                count = callback.call_count
                code = None
                if stop:
                    code = self.send(stop, snap["context"] if context is None else context)
                    attempts.append(code)
                rows.append(dict(step=name, status=snap["status"], enabled=snap["enabled"],
                                 robot=snap["robot"], bridge=snap["bridge"], online=snap["online"],
                                 zero=snap["zero"], context=snap["context"], nav=snap["nav"],
                                 requested_context=(context if context is not None else snap["context"])
                                 if stop else None,
                                 pixels=snap["info"]["observed_pixels"], request=stop,
                                 accumulated_frames=self.twin.viewer.accumulated_frames,
                                 http=code, requests=len(attempts), accepted=attempts.count(200),
                                 rejected=sum(c != 200 for c in attempts),
                                 callbacks=callback.call_count, callback_delta=callback.call_count-count,
                                 suggestion=self.read()["suggestion"],
                                 phase=self.read()["dispatch"]["phase"],
                                 approvals=len(self.sim.audit.approvals),
                                 starts=len(self.sim.audit.starts), nonzero=self.sim.audit.nonzero))
                self.assertEqual(code, want)
                self.stationary()
                return snap

            initial = step("normal-explicit", stop="stop-B", want=200)
            self.assertEqual(self.read()["suggestion"], "stop-B")
            self.assertIn("stop-K", [s["stop"] for s in initial["nav"]["stops"]])
            accumulated = self.twin.viewer.accumulated_frames
            self.tick(2)
            apply = self.twin.apply
            with patch.object(self.twin, "apply", side_effect=lambda frame, pose, obs:
                              apply(frame, dict(pose, valid=True, confidence=.1), obs)):
                self.feed()
            lost = step("low-confidence-current-context-unused-stop", stop="stop-K", want=400)
            self.assertTrue(lost["online"] and lost["bridge"] and lost["zero"])
            self.assertEqual(lost["nav"], initial["nav"])
            self.assertEqual(lost["status"], "low_confidence")
            self.assertIsNone(lost["robot"])
            self.assertEqual(lost["info"]["observed_pixels"], initial["info"]["observed_pixels"])
            self.assertEqual(self.twin.viewer.accumulated_frames, accumulated)
            self.assertEqual(callback.call_count, 1)
            self.tick(2)
            receive = self.twin.receive
            with patch.object(self.twin, "receive",
                              side_effect=lambda gen, serial, console, video, **kw:
                              receive(gen, serial, console, None, **kw)):
                self.feed()
            self.assertEqual(step("missing-frame", stop="stop-K", want=400)["status"], "missing_frame")
            self.assertFalse(self.local("DESTINATION")["preview"]["approved"])
            self.local("APPROVE")
            self.tick(10)
            step("approved-before-disconnect")
            self.assertEqual(self.read()["dispatch"]["phase"], "APPROVED")
            self.sim.disconnect()
            self.tick(2)
            self.feed()
            self.assertFalse(step("disconnected", stop="stop-K", want=400)["online"])
            self.sim.connect()
            self.tick(10)
            self.local("CLAIM")
            self.tick(10)
            self.local("RESET")
            self.tick(6)
            self.local("SET_MODE")
            self.tick(6)
            self.feed()
            recovered = step("new-origin-no-automatic-send")
            self.assertTrue(recovered["enabled"])
            self.assertNotEqual(recovered["context"], initial["context"])
            self.assertIsNone(self.read()["suggestion"])
            self.assertEqual(len(self.sim.audit.approvals), 1)
            self.assertNotEqual(self.read()["dispatch"]["phase"], "APPROVED")
            step("previous-context", stop="stop-B", context=initial["context"], want=400)
            self.assertEqual(callback.call_count, 1)
            step("explicit-reselection", stop="stop-B", want=200)
            self.assertEqual(callback.call_count, 2)
            self.assertEqual(self.read()["suggestion"], "stop-B")
            self.assertEqual(len(self.sim.audit.approvals), 1)
            self.assertFalse(self.local("DESTINATION")["preview"]["approved"])
            self.local("APPROVE")
            self.tick(10)
            step("operator-approved-without-start")
            self.assertEqual(len(self.sim.audit.approvals), 2)

    @staticmethod
    def _save_request_trace(rows):
        if path := os.getenv("JETANK_REQUEST_TRACE"):
            write_json(path, rows)

    def test_pc_request_then_local_approval_has_no_output(self):
        self.start_pc()
        self.assertEqual(self.send(), 200)
        self.assertEqual(self.read()["suggestion"], "stop-B")
        self.assertFalse(self.sim.audit.approvals)
        self.stationary()
        self.assertFalse(self.local("DESTINATION")["preview"]["approved"])
        self.local("APPROVE")
        self.tick(10)
        self.assertEqual(len(self.sim.audit.approvals), 1)
        self.stationary()
