"""Local SQLite, synthetic controller inputs and a process-local Firebase double."""

import copy
from dataclasses import replace
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from agv_system.control import Connected, Controller, LockWrite, Message, Record, State, StopReply
from agv_system.storage import (
    AGVStore, BATCH_BYTES, CapacityError, Conflict, Limits, LocalFirebase, RPiStore,
    StorageError, directory_bytes, encode, item_id, transfer,
)

MiB = 1024 * 1024


class SpoolCase(unittest.TestCase):
    budget_bytes = 2 * MiB

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.now = 1700000000
        self.options = dict(limits=Limits(self.budget_bytes), clock=lambda: self.now)
        self.remote = LocalFirebase()
        self.serial = 0
        self.agv = self.open_store("a", create=True)
        self.rpi = self.open_store("r", create=True)
        self.rpi.reconcile(None)
        self.report = self.agv.boot_report("B1", checks_ok=True, zero_confirmed=True)

    def open_store(self, name, create=False):
        cls = AGVStore if name == "a" else RPiStore
        store = cls(self.root / name, create=create, **self.options)
        self.addCleanup(store.close)
        return store

    def reboot_rpi(self):
        self.rpi.close()
        self.rpi = self.open_store("r")

    def reboot_agv(self):
        self.agv.close()
        self.agv = self.open_store("a")
        return self.agv.boot_report("B2", checks_ok=True, zero_confirmed=True)

    def event(self, kind="INHIBIT", run="A", env="E"):
        self.serial += 1
        return Record(f"{self.agv.boot_id}:event:{self.serial}", self.agv.boot_id, run, env,
                      "v1", None, 2, 1, kind, "ZERO_CONFIRMED" if kind == "RUN_ENDED" else "OK",
                      self.serial)

    def record(self, *args):
        return self.agv.record(self.event(*args))

    def sync(self, run="A"):
        batch = self.agv.next_batch(run)
        receipt = self.rpi.receive(batch)
        self.assertEqual(receipt["retry_ids"], [])
        self.assertEqual(self.agv.apply_receipt(receipt), len(batch["items"]))
        return batch

    def pressure(self, store, percent):
        path = store.root / "synthetic.log"
        with path.open("wb") as f:
            size = store.limits.budget_bytes * percent
            f.truncate((size + 99) // 100 - directory_bytes(store.root))
        self.assertLessEqual(directory_bytes(store.root), store.limits.budget_bytes)
        return path


class Synchronization(SpoolCase):
    def test_14_remote_backoff_and_restart(self):
        self.record("RUN_OPENED")
        self.sync()
        for warning, delay in (("OFFLINE", 1), ("AUTH", 2), ("QUOTA", 4)):
            self.remote.failure = warning
            self.assertFalse(self.rpi.upload_one(self.remote))
            self.reboot_rpi()
            self.rpi.reconcile("A", "E", "v1")
            self.assertEqual(self.rpi.stats()["warnings"], {warning: 1})
            self.assertIsNone(self.rpi.upload_one(self.remote))
            self.assertEqual(self.rpi.maintain(), 0)
            self.now += delay
        self.remote.failure = None
        self.assertTrue(self.rpi.upload_one(self.remote))
        self.assertEqual(self.rpi.stats()["warnings"], {})
        self.assertEqual(self.remote.put_count, 1)
        self.assertEqual(self.rpi.stats()["last_confirmed_at"], self.now)

    def test_19_lost_receipt_crash_after_put_and_duplicate(self):
        event = self.event("RUN_OPENED")
        key = self.agv.record(event)
        self.assertEqual(key, self.agv.record(event))
        with self.assertRaises(Conflict):
            self.agv.record(replace(event, reason="changed"))
        first = self.agv.next_batch()
        lost = self.rpi.receive(first)
        self.reboot_rpi()
        self.assertEqual(self.agv.maintain(), 0)
        self.assertEqual(self.rpi.maintain(), 0)
        self.assertEqual(self.agv.stats()["pending_count"], 1)
        retry = self.agv.next_batch()
        self.assertNotEqual(first["batch_id"], retry["batch_id"])
        self.assertEqual(first["items"], retry["items"])
        self.assertEqual(self.agv.apply_receipt(lost), 0)
        receipt = self.rpi.receive(retry)
        self.assertEqual(receipt["stored_ids"], [key])
        self.assertEqual(self.rpi.stats()["pending_count"], 1)
        self.assertEqual(self.agv.apply_receipt(receipt), 1)
        self.assertEqual(self.agv.apply_receipt(receipt), 0)
        self.assertEqual(self.agv.maintain(), 1)
        job = self.rpi.next_upload()
        transfer(self.remote, job)  # Power loss before finish_upload.
        self.reboot_rpi()
        self.assertEqual(self.rpi.stats()["pending_count"], 1)
        self.assertEqual(self.rpi.maintain(), 0)
        self.assertTrue(self.rpi.upload_one(self.remote))
        self.assertEqual(list(self.remote.documents), [key])
        self.assertEqual(self.remote.put_count, 1)
        self.assertEqual(self.rpi.maintain(), 1)
        self.assertEqual(self.rpi.receive(first)["stored_ids"], [key])
        self.assertIsNone(self.rpi.next_upload())

    def test_19_partial_receipt_gaps_and_scope(self):
        keys = [self.record("RUN_OPENED"), self.record(), self.record("RUN_ENDED")]
        batch = self.agv.next_batch()
        bad = copy.deepcopy(batch)
        bad["items"][1]["seq"] = 99
        receipt = self.rpi.receive(bad)
        self.assertEqual(receipt["retry_ids"], [keys[1]])
        self.assertEqual(self.rpi.progress("A")["missing_ranges"], [[2, 2]])
        with self.assertRaises(Conflict):
            self.agv.apply_receipt({"type": "PUBACK"})
        with self.assertRaises(Conflict):
            self.agv.apply_receipt(dict(receipt, device_id="other"))
        with self.assertRaises(Conflict):
            self.agv.apply_receipt(dict(receipt, retry_ids=keys))
        for field in ("batch_id", "run_id"):
            self.assertEqual(self.agv.apply_receipt(dict(receipt, **{field: "wrong"})), 0)
        receipt["stored_ids"].append(item_id("AGV_01", "A", 8))
        self.assertEqual(self.agv.apply_receipt(receipt), 2)
        for _ in range(2):
            self.assertTrue(self.rpi.upload_one(self.remote))
        for store in (self.agv, self.rpi):
            store.maintain()
            self.assertEqual(store.progress("A")["confirmed_ranges"], [[1, 1], [3, 3]])
            self.assertEqual(store.progress("A")["prefix"], 1)
        self.assertEqual(self.sync()["items"], batch["items"][1:2])
        self.assertTrue(self.rpi.upload_one(self.remote))
        for store in (self.agv, self.rpi):
            store.maintain()
            self.assertEqual(store.progress("A")["confirmed_ranges"], [[1, 3]])
            self.assertEqual(store.progress("A")["prefix"], 3)
            self.assertEqual(store.progress("A")["missing_ranges"], [])

    def test_19_files_verified_and_cleanup_interrupted_on_both_sides(self):
        self.record("RUN_OPENED")
        self.sync()
        self.assertTrue(self.rpi.upload_one(self.remote))
        self.agv.maintain()
        self.rpi.maintain()
        data = b"attachment"
        key = self.agv.attach("A", 12, data)
        batch = self.agv.next_batch()
        for files in ({}, {key: b"short"}, {key: b"x" * len(data)}):
            self.assertEqual(self.rpi.receive(batch, files=files)["stored_ids"], [])
            self.assertEqual(self.rpi.stats()["pending_count"], 0)
        receipt = self.rpi.receive(batch, files={key: self.agv.attachment(key)})
        self.assertEqual(self.rpi.attachment(key), data)
        self.assertEqual(self.agv.maintain(), 0)
        self.assertEqual(self.agv.apply_receipt(receipt), 1)
        self.assertEqual(self.rpi.maintain(), 0)
        self.assertTrue(self.rpi.upload_one(self.remote))
        self.assertEqual(self.remote.documents[key].data, data)
        for name, store in (("a", self.agv), ("r", self.rpi)):
            with patch("agv_system.storage._spool._sync_directory", side_effect=OSError("cut")):
                with self.assertRaises(OSError):
                    store.maintain()
            self.assertFalse(list(store.files.iterdir()))
            store.close()
            recovered = self.open_store(name)
            self.assertEqual(recovered.maintain(), 1)
            self.assertEqual(recovered.maintain(), 0)
            self.assertEqual(recovered.stats()["pending_count"], 0)

    def test_19_no_ack_on_unverified_put(self):
        self.record("RUN_OPENED")
        self.sync()
        with patch.object(self.remote, "put", return_value=None):
            self.assertFalse(self.rpi.upload_one(self.remote))
        self.assertEqual(self.rpi.stats()["warnings"], {"UNCONFIRMED": 1})
        self.assertEqual(self.rpi.maintain(), 0)
        self.now += 1
        with patch.object(self.remote, "lookup", return_value="wrong"):
            self.assertFalse(self.rpi.upload_one(self.remote))
        self.assertEqual(self.rpi.stats()["warnings"], {"ID_CONFLICT": 1})
        self.assertEqual(self.rpi.stats()["pending_count"], 1)

    def test_19_abort_mid_transaction_and_reopen_real_wal(self):
        self.record("RUN_OPENED")
        self.sync()
        self.rpi.close()
        script = """
import os,sys
from agv_system.storage import RPiStore
r=RPiStore(sys.argv[1])
r.db.execute("UPDATE settings SET omissions=2")
r.db.execute("BEGIN IMMEDIATE")
r.db.execute("DELETE FROM outbox")
os._exit(37)
"""
        result = subprocess.run([sys.executable, "-B", "-S", "-X", "utf8", "-c", script,
                                 str(self.root / "r")], timeout=20)
        self.assertEqual(result.returncode, 37)
        self.assertGreater((self.root / "r" / "spool.sqlite-wal").stat().st_size, 0)
        self.rpi = self.open_store("r")
        self.assertEqual(self.rpi.stats()["omission_count"], 2)
        self.assertEqual(self.rpi.stats()["pending_count"], 1)
        self.assertTrue(self.rpi.upload_one(self.remote))

    def test_21_run_b_control_during_late_upload_of_a(self):
        # 2A synthetic control inputs, no motor backend.
        fsm = Controller("B1", mock_max_pwm=.4, require_view=False)
        state = fsm.step(0, self.report, Connected("C"))
        link = dict(boot_id="B1", connection_id="C", session_id="S", tick_id=state.tick.tick_id)

        def command(t, op, **data):
            return fsm.step(t, Message("cmd/control", dict(**link, op=op, command_id=str(t),
                            expected_rev=state.status.state_rev, **data)))

        state = command(1, "CLAIM")
        state = fsm.step(2, Message("link/echo", link))
        state = command(3, "OPEN_RUN", run_id="A", environment_id="E", map_version="v1")
        self.rpi.reconcile("A", "E", "v1")
        for record in state.records:
            self.agv.record(record)
        state = command(4, "END_RUN", run_id="A")
        for record in state.records:
            self.agv.record(record)
        state = fsm.step(5, StopReply(state.stop.stop_id, "stop_returned"))
        for record in state.records:
            self.agv.record(record)
        previous = self.sync()
        self.rpi.reconcile(None)
        self.remote.failure = "OFFLINE"
        self.assertFalse(self.rpi.upload_one(self.remote))
        self.assertTrue(self.rpi.can_open_run("B"))
        self.now += 1
        job = self.rpi.next_upload()
        self.assertEqual(job.run_id, "A")
        state = command(6, "OPEN_RUN", run_id="B", environment_id="other", map_version=None)
        self.assertEqual(state.status.run_id, "B")
        for record in state.records:
            self.agv.record(record)
        self.rpi.reconcile("B", "other")
        self.sync("B")
        state = command(7, "SET_MODE", run_id="B", mode="MANUAL")
        state = fsm.step(8, StopReply(state.stop.stop_id, "stop_returned"))
        for seq in (1, 2):
            tick = fsm.step(50 * seq).tick
            manual = dict(link, run_id="B", drive_epoch=state.status.drive_epoch, seq=seq,
                          deadman=seq == 2, throttle=.3 if seq == 2 else 0., steering=0.,
                          view_frame_id=1, tick_id=tick.tick_id)
            state = fsm.step(50 * seq + 1, Message("cmd/manual", manual))
        self.assertEqual(state.permit.run_id, "B")
        self.remote.failure = None
        self.assertTrue(self.rpi.finish_upload(transfer(self.remote, job)))
        self.assertFalse(self.rpi.receive(previous)["retry_ids"])
        self.assertEqual(self.rpi.active_run, "B")
        self.assertEqual(self.rpi.progress("B")["confirmed_ranges"], [])
        self.assertEqual(self.rpi.progress("A")["confirmed_ranges"], [[1, 1]])
        self.assertEqual(fsm.step(102).permit, state.permit)


class QuotaAndRecovery(SpoolCase):
    def test_monitor_lock_wait_is_bounded_and_failed_write_does_not_commit(self):
        for store in (self.agv, self.rpi):
            timeout = store.db.execute("PRAGMA busy_timeout").fetchone()[0]
            self.assertGreater(timeout, 0)
            self.assertLessEqual(timeout, 15)
            path = (store.root / "spool.sqlite").as_uri()
            monitor = sqlite3.connect(path + "?mode=ro", uri=True)
            try:
                monitor.execute("BEGIN")
                monitor.execute("SELECT * FROM settings").fetchall()
                with store._write() as db:
                    db.execute("UPDATE settings SET omissions=1")
                with self.assertRaisesRegex(StorageError, "checkpoint blocked"):
                    with store._write() as db:
                        db.execute("UPDATE settings SET omissions=2")
            finally:
                monitor.close()
            self.assertEqual(store._settings()["omissions"], 1)
            with store._write() as db:
                db.execute("UPDATE settings SET omissions=3")
            self.assertEqual(store._settings()["omissions"], 3)
            self.assertEqual(store.checkpoint, (0, 0, 0))

    def test_22_history_before_state_does_not_open_run(self):
        self.record("RUN_OPENED")
        self.agv.sample("A", "inference", 100, 12)
        self.agv.flush_stats("A", before_ms=1000)
        batch = self.agv.next_batch()
        early = dict(batch, items=batch["items"][1:])
        self.assertFalse(self.rpi.receive(early)["retry_ids"])
        self.assertIsNone(self.rpi.active_run)
        self.assertEqual(self.rpi.progress("A")["missing_ranges"], [[1, 1]])
        self.rpi.reconcile("A", "E", "v1")
        self.assertFalse(self.rpi.receive(batch)["retry_ids"])
        self.assertEqual(self.rpi.progress("A")["missing_ranges"], [])
        self.assertEqual(self.rpi.stats()["pending_count"], 2)

    def test_20_emergency_end_does_not_depend_on_stats_expansion(self):
        self.record("RUN_OPENED")
        self.agv.sample("A", "latency", 300, 3)
        self.agv.sample("A", "latency", 400, 6)
        self.record("FAULT")
        self.pressure(self.agv, 97)
        self.record("RUN_ENDED")
        self.assertIsNone(self.agv.active_run)
        self.assertEqual(self.agv.stats()["omission_count"], 2)
        self.assertEqual(self.agv.stats()["staged_windows"], 0)
        items = self.sync()["items"]
        self.assertEqual([i["kind"] for i in items], ["RUN_OPENED", "FAULT", "RUN_ENDED"])
        self.assertEqual(items[-1]["payload"]["omitted_stats"],
                         dict(first_ms=300, last_ms=400, count=2))
        self.assertEqual(self.rpi.stats()["omission_count"], 2)
        self.assertLessEqual(directory_bytes(self.agv.root), 2 * MiB)

    def test_20_failed_event_range_survives_until_boundary(self):
        self.record("RUN_OPENED")
        held = self.pressure(self.agv, 100)
        for _ in range(10):
            with self.assertRaises(CapacityError):
                self.record()
        self.assertEqual(self.agv.stats()["possible_loss_ids"], ["B1:event:2", "B1:event:11"])
        self.assertEqual(self.agv.stats()["possible_loss_count"], 10)
        held.unlink()
        self.record("FAULT")
        self.record("RUN_ENDED")
        end = self.sync()["items"][-1]["payload"]["summary"]
        self.assertEqual((end["loss_first"], end["loss_last"]), ("B1:event:2", "B1:event:11"))
        self.assertEqual(self.rpi.stats()["omission_count"], 10)

    def test_20_budget_stages_and_rollup(self):
        self.record("RUN_OPENED")
        for t, value in ((50, 2), (51, 3), (1050, 4), (10050, 7)):
            self.agv.sample("A", "pwm", t, value)
        self.assertEqual(self.agv.stats()["staged_windows"], 3)
        self.pressure(self.agv, 80)
        self.assertEqual(self.agv.stage, "NO_OPTIONAL")
        with self.assertRaises(CapacityError):
            self.agv.attach("A", 12, b"image")
        self.pressure(self.agv, 90)
        self.assertEqual(self.agv.stage, "COMPACT")
        self.agv.maintain()
        self.assertEqual(self.agv.stats()["staged_windows"], 2)
        self.assertEqual(self.agv.stats()["compacted_count"], 1)
        self.agv.flush_stats("A")
        items = self.agv.next_batch()["items"]
        first, second = [i["payload"] for i in items if i["kind"] == "STATS"]
        self.assertEqual((first["first_ms"], first["last_ms"], first["width_ms"]), (50, 1050, 10000))
        self.assertEqual((first["low"], first["high"], first["total"], first["count"]), (2, 4, 9, 3))
        self.assertEqual(second["count"], 1)
        self.pressure(self.agv, 95)
        self.assertEqual(self.agv.stage, "HOLD")
        self.assertEqual(self.agv.active_run, "A")
        self.record("INHIBIT")
        self.record("RUN_ENDED")
        self.assertFalse(self.agv.can_open_run("B"))
        with self.assertRaises(Conflict):
            self.record("RUN_OPENED", "B")
        self.assertEqual(self.agv.stats()["pending_count"], 5)
        self.assertEqual(self.agv.maintain(), 0)
        self.assertLessEqual(directory_bytes(self.agv.root), 2 * MiB)

    def test_20_entire_directory_including_shm_temp_and_cache(self):
        self.assertEqual(self.agv.stats()["limit_bytes"], 2 * MiB)
        tiny = Limits(200000, 60, 70, 80)
        self.assertEqual(tiny.stage(120000), "NO_OPTIONAL")
        self.assertEqual(tiny.stage(140000), "COMPACT")
        self.assertEqual(tiny.stage(160000), "HOLD")
        for store in (self.agv, self.rpi):
            before = directory_bytes(store.root)
            self.assertTrue((store.root / "spool.sqlite-shm").exists())
            with patch.object(store, "_checkpoint"):
                with store._write() as db:
                    db.execute("UPDATE settings SET omissions=1")
            wal_bytes = (store.root / "spool.sqlite-wal").stat().st_size
            self.assertGreater(wal_bytes, 0)
            cache = store.root / "cache"
            cache.mkdir()
            (cache / "map").write_bytes(b"map")
            (store.root / "download.tmp").write_bytes(b"temp")
            (store.files / ("1" * 64 + ".part")).write_bytes(b"part")
            self.assertEqual(store.stats()["used_bytes"], before + wal_bytes + 11)
            store._checkpoint()
            store.maintain()
            self.assertEqual(store.stats()["used_bytes"], before + 7)
            self.assertEqual(store.stats()["wal_checkpoint"], (0, 0, 0))
            self.pressure(store, 95)
            self.assertFalse(store.can_open_run("X"))

    def test_20_rpi_pressure_partial_retry_and_disk_floor(self):
        first = self.record("RUN_OPENED")
        file = self.agv.attach("A", 0, b"image")
        batch = self.agv.next_batch()
        path = self.pressure(self.rpi, 90)
        receipt = self.rpi.receive(batch, files={file: b"image"})
        self.assertEqual(receipt["stored_ids"], [first])
        self.assertEqual(receipt["retry_ids"], [file])
        self.assertEqual(self.agv.apply_receipt(receipt), 1)
        self.agv.sample("A", "pwm", 0, .1)
        self.agv.sample("A", "pwm", 1000, .2)
        self.assertEqual(self.agv.stats()["compacted_count"], 1)
        self.assertEqual(self.agv.maintain(), 1)
        self.assertEqual(self.agv.attachment(file), b"image")
        self.pressure(self.rpi, 100)
        self.assertEqual(self.rpi.receive(batch)["stored_ids"], [first])
        self.assertLessEqual(directory_bytes(self.rpi.root), 2 * MiB)
        path.unlink()
        batch = self.agv.next_batch()
        with patch("agv_system.storage._database.shutil.disk_usage") as disk:
            disk.return_value.free = 100
            self.assertFalse(self.rpi.receive(batch, files={file: b"image"})["stored_ids"])
        self.assertEqual(self.rpi.receive(batch, files={file: b"image"})["stored_ids"], [file])

    def test_20_offline_fill_wal_peak_and_drain(self):
        # Grow the actual DB without a filler file. Observe before TRUNCATE and
        # after it so the budget check includes transient WAL and checkpoint growth.
        for store in (self.agv, self.rpi):
            store.limits = Limits(320 * 1024)
            checkpoint = store._checkpoint

            def observe(s=store, action=checkpoint):
                self.assertLessEqual(directory_bytes(s.root), s.limits.budget_bytes)
                action()
                self.assertLessEqual(directory_bytes(s.root), s.limits.budget_bytes)

            store._checkpoint = observe
        self.record("RUN_OPENED")
        with self.assertRaises(CapacityError):
            for _ in range(30):
                self.agv.record(replace(self.event("FAULT"), reason="x" * 14000))
        count = self.agv.stats()["pending_count"]
        self.assertGreater(count, 2)
        self.assertEqual(self.agv.maintain(), 0)
        while self.agv.stats()["pending_count"]:
            self.sync()
            self.agv.maintain()
        self.assertEqual(self.rpi.stats()["pending_count"], count)
        while self.rpi.upload_one(self.remote):
            self.rpi.maintain()
        self.assertEqual(len(self.remote.documents), count)
        self.assertEqual(self.rpi.stats()["pending_count"], 0)
        self.record("RUN_ENDED")
        self.sync()

    def test_20_sqlite_failure_rolls_back_item_outbox_and_boundary(self):
        for store in (self.agv, self.rpi):
            store.db.execute("""
                CREATE TEMP TRIGGER fail BEFORE INSERT ON outbox
                BEGIN SELECT RAISE(ABORT,'write failure'); END
            """)
        event = self.event("RUN_OPENED")
        with self.assertRaises(sqlite3.IntegrityError):
            self.agv.record(event)
        self.assertIsNone(self.agv.active_run)
        self.assertEqual(self.agv.db.execute("SELECT count(*) FROM items").fetchone()[0], 0)
        self.agv.db.execute("DROP TRIGGER fail")
        first = self.agv.record(event)
        file = self.agv.attach("A", 1, b"image")
        batch = self.agv.next_batch()
        failed = self.rpi.receive(batch, files={file: b"image"})
        self.assertEqual(failed["stored_ids"], [])
        self.assertEqual(failed["retry_ids"], [first, file])
        self.assertEqual(self.rpi.db.execute("SELECT count(*) FROM items").fetchone()[0], 0)
        self.assertIn("write failure", self.rpi.stats()["last_error"])
        self.rpi.maintain()
        self.assertFalse(list(self.rpi.files.iterdir()))
        self.rpi.db.execute("DROP TRIGGER fail")
        self.assertEqual(self.rpi.receive(batch, files={file: b"image"})["stored_ids"], [first, file])

    def test_20_failed_essential_record_visible_and_stop_independent(self):
        self.record("RUN_OPENED")
        self.record()
        failed = self.event("FAULT")
        path = self.pressure(self.agv, 100)
        with self.assertRaises(CapacityError):
            self.agv.record(failed)
        self.assertEqual(self.agv.stats()["possible_loss_ids"], [failed.event_id])
        self.assertTrue(self.agv.stats()["last_error"])
        self.assertEqual(self.agv.stats()["pending_count"], 2)
        fsm = Controller("B1")
        fsm.step(0, self.report)
        stop = fsm.step(1, Message("cmd/stop", dict(op="LOCK_STOP", command_id="K", reason="TEST")))
        self.assertIsNone(stop.permit)
        self.assertIsNotNone(stop.stop)
        reply = self.agv.store_lock(stop.lock_write)
        self.assertFalse(reply.ok)
        result = fsm.step(2, StopReply(stop.stop.stop_id, "stop_returned"), reply)
        self.assertEqual(result.status.state, State.FAULT)
        self.assertIsNone(result.permit)
        self.assertEqual(directory_bytes(self.agv.root), 2 * MiB)
        path.unlink()
        self.record("RUN_ENDED")
        last = self.sync()["items"][-1]["payload"]
        self.assertEqual(last["possible_loss"], [failed.event_id])
        self.assertEqual(last["summary"]["omissions"], 1)
        for store in (self.agv, self.rpi):
            self.assertEqual(store.stats()["omission_count"], 1)

    def test_22_controller_lock_and_interrupted_boot(self):
        self.record("RUN_OPENED")
        self.rpi.reconcile("A", "E", "v1")
        self.sync()
        fsm = Controller("B1")
        fsm.step(0, self.report)
        stopped = fsm.step(1, Message("cmd/stop", dict(op="LOCK_STOP", command_id="K", reason="TEST")))
        request = stopped.lock_write
        self.assertTrue(self.agv.store_lock(request).ok)
        self.assertTrue(self.agv.store_lock(request).ok)
        self.assertFalse(self.agv.store_lock(replace(request, locked=False)).ok)
        self.assertTrue(self.agv.store_lock(LockWrite("B1:lock:3", True)).ok)
        self.assertFalse(self.agv.store_lock(LockWrite("B1:lock:2", False)).ok)
        report = self.reboot_agv()
        self.assertTrue(report.locked)
        self.assertEqual(report.interrupted_run_id, "A")
        self.assertFalse(self.agv.can_open_run())
        self.assertFalse(self.agv.store_lock(LockWrite("B1:lock:4", False)).ok)
        result = Controller("B2").step(0, report)
        self.assertEqual(result.status.state, State.STOP_LOCKED)
        self.assertIsNone(result.permit)
        self.assertIsNone(result.status.run_id)
        for record in result.records:
            self.agv.record(record)
        with self.assertRaises(Conflict):
            self.rpi.reconcile(None)
        self.assertFalse(self.rpi.can_open_run("B"))
        boundary = self.sync()["items"][-1]["payload"]
        self.assertEqual(boundary["summary"]["stop_result"], "UNKNOWN")
        self.assertEqual(boundary["environment_id"], "E")
        self.assertEqual(self.rpi.progress("A")["outcome"], "INTERRUPTED")
        self.rpi.reconcile(None)
        self.assertTrue(self.rpi.can_open_run("B"))
        self.assertFalse(self.rpi.can_open_run("A"))
        self.assertTrue(self.agv.store_lock(LockWrite("B2:lock:1", False)).ok)
        self.agv.close()
        self.agv = self.open_store("a")
        self.assertFalse(self.agv.boot_report("B3", checks_ok=True, zero_confirmed=True).locked)

    def test_22_rpi_only_restart_requires_reconciliation(self):
        self.record("RUN_OPENED")
        self.rpi.reconcile("A", "E", "v1")
        self.sync()
        self.reboot_rpi()
        self.assertFalse(self.rpi.stats()["reconciled"])
        self.assertEqual(self.rpi.active_run, "A")
        for args in (("A", "other", "v1"), ("A", "E", "v2"), ("B", "other"), (None,)):
            with self.assertRaises(Conflict):
                self.rpi.reconcile(*args)
        self.rpi.reconcile("A", "E", "v1")
        self.assertFalse(self.rpi.can_open_run())
        with self.assertRaises(Conflict):
            self.record("RUN_OPENED", "B", "other")
        with self.assertRaises(Conflict):
            self.record("INHIBIT", "A", "other")
        self.rpi.disconnected()
        self.assertFalse(self.rpi.stats()["reconciled"])
        self.record("RUN_ENDED")
        self.sync()
        self.assertEqual(self.rpi.active_run, "A")
        self.rpi.reconcile(None)
        self.assertTrue(self.rpi.can_open_run("B"))
        self.record("RUN_OPENED", "B", "other")
        self.rpi.reconcile("B", "other", "v1")

    def test_22_fail_closed_and_exclusive_owner(self):
        with self.assertRaises(OSError):
            self.open_store("a")
        with self.assertRaises(StorageError):
            AGVStore(self.root)
        self.agv.close()
        with self.assertRaises(Conflict):
            RPiStore(self.root / "a")
        with self.assertRaises(Conflict):
            self.open_store("a", create=True)
        self.agv = self.open_store("a")
        with patch.object(self.agv, "_settings", side_effect=sqlite3.OperationalError()):
            report = self.agv.boot_report("B2", checks_ok=True, zero_confirmed=True)
        self.assertIsNone(report.locked)
        self.assertEqual(Controller("B2").step(0, report).status.state, State.FAULT)
        self.assertFalse(self.agv.can_open_run())

    def test_cache_both_bounds_and_old_duplicate_probe(self):
        for n in range(21):
            run = str(n)
            self.now += 1
            self.record("RUN_OPENED", run)
            self.record("RUN_ENDED", run)
            batch = self.sync(run)
            if n == 0:
                old = batch
            self.assertTrue(self.rpi.upload_one(self.remote))
            self.assertTrue(self.rpi.upload_one(self.remote))
            self.agv.maintain()
            self.rpi.maintain()
        for store in (self.agv, self.rpi):
            self.assertEqual([i["run_id"] for i in store.summaries()], [str(n) for n in range(20, 0, -1)])
        self.assertEqual(self.rpi.receive(old)["stored_ids"], [])
        self.assertEqual(self.rpi.receive(old, remote=self.remote)["retry_ids"], [])
        self.assertEqual(self.rpi.stats()["pending_count"], 0)
        self.pressure(self.agv, 80)
        self.agv.maintain()
        self.assertEqual(self.agv.summaries(), [])
        self.now += 7 * 86400
        self.rpi.maintain()
        self.assertEqual(self.rpi.summaries(), [])
        self.assertEqual(self.rpi.db.execute("SELECT count(*) FROM cache").fetchone()[0], 0)

    def test_batch_utf8_byte_limit_and_event_conflicts(self):
        self.record("RUN_OPENED")
        for _ in range(5):
            self.agv.record(replace(self.event(), reason="도로" * 1800))
        batch = self.agv.next_batch()
        self.assertLessEqual(len(encode(batch)), BATCH_BYTES)
        self.assertLess(len(batch["items"]), 6)
        self.assertEqual(self.rpi.receive(json.loads(encode(batch)))["retry_ids"], [])
        bad = copy.deepcopy(batch)
        bad["items"][0]["payload"]["reason"] = "changed"
        self.assertEqual(self.rpi.receive(bad)["retry_ids"], [batch["items"][0]["item_id"]])
        with self.assertRaises(Conflict):
            self.rpi.receive(dict(batch, device_id="wrong"))
        with self.assertRaises(Conflict):
            self.rpi.receive(dict(batch, junk="x" * BATCH_BYTES))
        with self.assertRaises(Conflict):
            self.agv.record(replace(self.event(), reason="x" * BATCH_BYTES))
        self.assertEqual(self.agv.progress("A")["high"], 6)
