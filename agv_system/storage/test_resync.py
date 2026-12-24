"""Regression cases for bounded metadata, verified redelivery and HOLD."""

from copy import deepcopy
from dataclasses import replace
import sqlite3
from unittest.mock import patch

from agv_system.control import Controller, LockWrite
from agv_system.storage import CapacityError, Conflict, directory_bytes, item_id
from agv_system.storage.test_storage import SpoolCase


class BootHistory(SpoolCase):
    budget_bytes = 320 * 1024

    def boot_event(self):
        return replace(self.event(run=None, env=None), map_version=None)

    def check_rows(self, store, expected):
        rows = store.db.execute("""
            SELECT count(*),count(body),(SELECT count(*) FROM outbox) FROM items
        """).fetchone()
        self.assertEqual(tuple(rows), (expected,) * 3)
        self.assertEqual(store.stats()["pending_count"], expected)

    def test_20_boot_stream_reuse_and_long_gap(self):
        run = "@boot:B1"
        gap = 162
        for start in range(0, 320, 16):
            for n in range(start + 1, start + 17):
                event = self.boot_event()
                key = self.agv.record(event)
                self.assertEqual(key, item_id("AGV_01", run, n))
                if n == 1:
                    oldest = event
            batch = self.agv.next_batch()
            self.assertEqual(len(batch["items"]), 16)
            batch["items"] = [i for i in batch["items"] if i["seq"] != gap]
            receipt = self.rpi.receive(batch)
            self.assertFalse(receipt["retry_ids"])
            count = len(batch["items"])
            self.assertEqual(self.agv.apply_receipt(receipt), count)
            self.assertEqual(self.agv.maintain(), count)
            for _ in range(count):
                self.assertTrue(self.rpi.upload_one(self.remote))
            self.assertEqual(self.rpi.maintain(), count)
            for store in (self.agv, self.rpi):
                self.check_rows(store, int(store is self.agv and start >= 160))
                self.assertLess(directory_bytes(store.root), self.budget_bytes // 2)
                self.assertTrue(store.can_open_run("B"))
                self.assertIsNone(store.progress(run)["final_seq"])
                if start < 160:
                    self.assertEqual(store.progress(run)["prefix"], start + 16)
        self.assertEqual(self.agv.record(event), key)
        with self.assertRaises(Conflict):
            self.agv.record(replace(event, reason="changed"))
        with self.assertRaises(Conflict):
            self.agv.record(oldest)
        self.assertTrue(self.agv.store_lock(LockWrite("B1:lock:1", True)).ok)
        self.now += 8 * 86400
        report = self.reboot_agv()
        self.reboot_rpi()
        self.rpi.reconcile(None)
        self.assertTrue(report.locked)
        self.assertFalse(self.agv.can_open_run("B"))
        self.assertEqual(self.rpi.progress(run)["missing_ranges"], [[gap, gap]])
        self.assertEqual(self.agv.progress(run)["missing_ranges"], [])
        for store in (self.agv, self.rpi):
            self.assertEqual(store.progress(run)["confirmed_ranges"], [[1, 161], [163, 320]])
            self.assertEqual(store.db.execute("SELECT count(*) FROM boot_ranges").fetchone()[0], 1)
        # A late duplicate beyond the gap needs a matching remote digest.
        self.assertFalse(self.rpi.receive(batch)["stored_ids"])
        self.assertFalse(self.rpi.receive(batch, remote=self.remote)["retry_ids"])
        late = self.agv.next_batch(run)
        self.assertEqual([i["seq"] for i in late["items"]], [gap])
        self.assertFalse(self.rpi.receive(late)["retry_ids"])  # receipt lost
        self.assertTrue(self.rpi.upload_one(self.remote))
        self.rpi.maintain()
        retry = self.agv.next_batch(run)
        self.assertFalse(self.rpi.receive(retry)["stored_ids"])
        self.assertEqual(self.agv.apply_receipt(self.rpi.receive(retry, remote=self.remote)), 1)
        self.agv.maintain()
        for store in (self.agv, self.rpi):
            self.assertEqual(store.progress(run)["confirmed_ranges"], [[1, 320]])
            self.assertEqual(store.progress(run)["prefix"], 320)
            self.assertEqual(store.db.execute("SELECT count(*) FROM boot_ranges").fetchone()[0], 0)
            self.check_rows(store, 0)
        self.assertEqual(self.remote.put_count, 320)
        self.assertEqual(self.agv.record(self.boot_event()), item_id("AGV_01", "@boot:B2", 1))
        self.assertFalse(self.agv.store_lock(LockWrite("B1:lock:2", False)).ok)
        self.assertTrue(self.agv.store_lock(LockWrite("B2:lock:1", False)).ok)
        self.assertTrue(self.agv.can_open_run("B"))
        self.record("RUN_OPENED", "B")
        self.assertEqual(self.agv.active_run, "B")

    def test_20_old_cleaned_rows_recover_admission_and_rollback(self):
        run = "@boot:B1"
        self.assertTrue(self.agv.store_lock(LockWrite("B1:lock:1", True)).ok)
        # A store created by the previous version has already nulled the bodies.
        # Keep the high watermark, confirmation and FK relationship intact.
        for store in (self.agv, self.rpi):
            with store._write() as db:
                db.execute("INSERT INTO runs(run_id,high) VALUES(?,160)", (run,))
            for offset in range(0, 160, 4):
                with store._write(reclaim=True) as db:
                    for n in range(offset + 1, offset + 5):
                        key = item_id(store.device_id, run, n)
                        db.execute("""
                            INSERT INTO items(item_id,run_id,seq,event_id,digest,size,created)
                            VALUES(?,?,?,?,?,300,?)
                        """, (key, run, n, f"B1:event:{n}", "f"*64, self.now))
                        db.execute("INSERT INTO outbox(item_id,confirmed) VALUES(?,?)", (key, self.now))
            self.pressure(store, 84)
            self.assertFalse(store.can_open_run("B"))
            store.db.execute("""
                CREATE TEMP TRIGGER cut BEFORE UPDATE OF prefix ON runs
                BEGIN SELECT RAISE(ABORT, 'cut'); END
            """)
            with self.assertRaises(sqlite3.IntegrityError):
                store.maintain()
            self.assertEqual(store.progress(run)["prefix"], 0)
            for table in ("items", "outbox"):
                self.assertEqual(store.db.execute("SELECT count(*) FROM " + table).fetchone()[0], 160)
        self.assertTrue(self.reboot_agv().locked)
        self.reboot_rpi()
        self.rpi.reconcile(None)
        for store in (self.agv, self.rpi):
            store.maintain()
            self.check_rows(store, 0)
            self.assertEqual(store.progress(run)["prefix"], 160)
            self.assertEqual(store.db.execute("PRAGMA foreign_key_check").fetchall(), [])
        self.assertTrue(self.agv.stats()["locked"])
        self.assertTrue(self.agv.store_lock(LockWrite("B2:lock:1", False)).ok)
        self.assertTrue(self.agv.can_open_run("B"))
        self.assertTrue(self.rpi.can_open_run("B"))

    def test_19_sparse_confirmation_merges_only_adjacent_ranges(self):
        run = "@boot:B1"
        for _ in range(8):
            self.agv.record(self.boot_event())
        batch = self.agv.next_batch()

        def deliver(*indices):
            part = dict(batch, items=[batch["items"][i - 1] for i in indices])
            receipt = self.rpi.receive(part)
            self.assertFalse(receipt["retry_ids"])
            self.assertEqual(self.agv.apply_receipt(receipt), len(indices))
            self.agv.maintain()
            for _ in indices:
                self.assertTrue(self.rpi.upload_one(self.remote))
            self.rpi.maintain()

        deliver(3, 5, 7, 8)
        deliver(4)
        for store in (self.agv, self.rpi):
            progress = store.progress(run)
            self.assertEqual(progress["prefix"], 0)
            self.assertEqual(progress["confirmed_ranges"], [[3, 5], [7, 8]])
        self.assertEqual(self.rpi.progress(run)["missing_ranges"], [[1, 2], [6, 6]])
        deliver(2, 6)
        deliver(1)
        for store in (self.agv, self.rpi):
            self.assertEqual(store.progress(run)["prefix"], 8)
            self.check_rows(store, 0)
        self.assertFalse(self.rpi.receive(batch, remote=self.remote)["retry_ids"])
        self.assertEqual(self.remote.put_count, 8)


class VerifiedDuplicates(SpoolCase):
    def test_19_duplicate_requires_digest_even_with_cached_summary(self):
        ids = [self.record("RUN_OPENED"), self.record(), self.record("RUN_ENDED")]
        batch = self.sync()
        changed = deepcopy(batch)
        changed["items"][1]["payload"]["reason"] = "different"
        for state in ("pending", "cached", "expired"):
            with self.subTest(state=state):
                if state == "cached":
                    for _ in ids:
                        self.assertTrue(self.rpi.upload_one(self.remote))
                    self.rpi.maintain()
                    self.reboot_rpi()
                    self.assertEqual(len(self.rpi.summaries()), 1)
                if state == "expired":
                    self.now += 8 * 86400
                    self.rpi.maintain()
                    self.assertEqual(self.rpi.summaries(), [])
                rc = self.rpi.receive(changed, remote=self.remote)
                self.assertEqual(rc["stored_ids"], [ids[0], ids[2]])
                self.assertEqual(rc["retry_ids"], [ids[1]])
                self.assertEqual(rc["reasons"][ids[1]], "Conflict")
                self.assertEqual(self.rpi.receive(batch, remote=self.remote)["stored_ids"], ids)
                self.remote.failure = "OFFLINE"
                for remote in (None, self.remote):
                    rc = self.rpi.receive(batch, remote=remote)
                    self.assertEqual(rc["stored_ids"], ids if state == "pending" else [])
                    self.assertEqual(rc["retry_ids"], [] if state == "pending" else ids)
                    self.assertNotIn(ids[1], self.rpi.receive(changed, remote=remote)["stored_ids"])
                self.remote.failure = None
        with patch.object(self.remote, "lookup", return_value=None):
            self.assertEqual(self.rpi.receive(batch, remote=self.remote)["retry_ids"], ids)
        self.assertEqual(self.remote.put_count, 3)
        self.assertEqual(self.rpi.stats()["pending_count"], 0)
        self.assertEqual(self.rpi.db.execute("SELECT count(*) FROM items").fetchone()[0], 0)


class HoldStatistics(SpoolCase):
    def staged(self, count):
        self.record("RUN_OPENED")
        for n in range(count):
            self.agv.sample("A", "pwm", n * 10000, n)
        return self.pressure(self.agv, 95)

    def test_20_hold_and_resume_ordinary_windows(self):
        filler = self.staged(40)
        used = directory_bytes(self.agv.root)
        self.assertEqual(self.agv.stage, "HOLD")
        with self.assertRaises(CapacityError):
            self.agv.sample("A", "pwm", 400000, 1)
        self.assertFalse(self.agv.flush_stats("A"))
        self.assertEqual(directory_bytes(self.agv.root), used)
        self.assertEqual(self.agv.stats()["staged_windows"], 40)
        self.assertEqual(self.agv.stats()["pending_count"], 1)
        self.assertEqual(self.agv.progress("A")["high"], 1)
        filler.unlink()
        self.assertTrue(self.agv.flush_stats("A", before_ms=10000))
        self.assertEqual(self.agv.stats()["staged_windows"], 39)
        self.assertTrue(self.agv.flush_stats("A"))
        self.assertEqual(self.agv.stats()["pending_count"], 41)
        self.assertEqual(self.agv.stats()["staged_windows"], 0)
        self.assertEqual(self.agv.stats()["omission_count"], 0)

    def test_20_hold_terminal_rollback_and_omission(self):
        self.staged(40)
        self.record("FAULT")
        end = self.event("RUN_ENDED")
        self.agv.db.execute("""
            CREATE TEMP TRIGGER cut BEFORE INSERT ON outbox
            BEGIN SELECT RAISE(ABORT,'cut'); END
        """)
        with self.assertRaises(sqlite3.IntegrityError):
            self.agv.record(end)
        self.assertEqual(self.agv.active_run, "A")
        self.assertEqual(self.agv.stats()["staged_windows"], 40)
        self.assertEqual(self.agv.stats()["omission_count"], 0)
        self.agv.db.execute("DROP TRIGGER cut")
        self.agv.record(end)
        items = self.sync()["items"]
        self.assertEqual([i["kind"] for i in items], ["RUN_OPENED", "FAULT", "RUN_ENDED"])
        self.assertEqual(items[-1]["payload"]["omitted_stats"],
                         dict(first_ms=0, last_ms=390000, count=40))
        self.assertEqual(items[-1]["payload"]["summary"]["last_seq"], 3)
        self.assertEqual(self.agv.stats()["staged_windows"], 0)
        for store in (self.agv, self.rpi):
            self.assertEqual(store.stats()["omission_count"], 40)

    def test_22_hold_interrupted_preserves_sealed_items(self):
        self.staged(1).unlink()
        self.agv.flush_stats("A")
        for t in (10001, 10002, 20001):
            self.agv.sample("A", "pwm", t, .2)
        self.pressure(self.agv, 95)
        report = self.reboot_agv()
        self.assertEqual(report.interrupted_run_id, "A")
        self.assertEqual(self.agv.stage, "HOLD")
        result = Controller("B2").step(0, report)
        for event in result.records:
            self.agv.record(event)
        batch = self.sync()
        self.assertEqual([i["kind"] for i in batch["items"]], ["RUN_OPENED", "STATS", "INTERRUPTED"])
        payload = batch["items"][-1]["payload"]
        self.assertEqual(payload["omitted_stats"], dict(first_ms=10001, last_ms=20001, count=3))
        self.assertEqual(payload["summary"]["stop_result"], "UNKNOWN")
        self.assertEqual(payload["summary"]["omissions"], 3)
        self.assertEqual(self.agv.stats()["staged_windows"], 0)
        self.assertFalse(self.agv.can_open_run("B"))
        self.assertEqual(self.rpi.stats()["pending_count"], 3)

    def test_20_flush_stops_before_projected_growth_crosses_hold(self):
        for_initial_hold = self.staged(8)
        # Compact once, then leave only a single byte before the HOLD mark.
        self.pressure(self.agv, 90)
        self.agv.maintain()
        self.pressure(self.agv, 95)
        with for_initial_hold.open("r+b") as stream:
            stream.truncate(for_initial_hold.stat().st_size - 1)
        self.assertEqual(self.agv.stage, "COMPACT")
        with self.assertRaises(CapacityError):
            self.agv.flush_stats("A")
        stats = self.agv.stats()
        self.assertEqual(stats["stage"], "COMPACT")
        self.assertGreater(stats["staged_windows"], 0)
        self.assertEqual(stats["pending_count"] + stats["staged_windows"], 9)
        for_initial_hold.unlink()
        self.assertTrue(self.agv.flush_stats("A"))
        self.assertEqual(self.agv.progress("A")["high"], 9)
