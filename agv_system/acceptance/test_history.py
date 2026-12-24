"""9A checks across 3A, the two 4A SQLite owners and the 4B/7C handoff."""
from threading import Event
from types import SimpleNamespace
import unittest

from agv_system.console import Console
from agv_system.console.demo import DemoStorage, exchange_history
from agv_system.console.runtime import HistoryWorker
from agv_system.storage.test_storage import SpoolCase
from agv_system.transport import EDGE, SERVER, Packet
from agv_system.transport.history import History, HISTORY_LIMIT, RECEIPT_TIMEOUT_S
from agv_system.transport.test_history import batch


class DurableReceipts(SpoolCase):
    def publish(self, tx, rx):
        outgoing = self.agv.next_batch("A")
        tx.send_batch(outgoing)
        rx.enqueue(tx.outgoing()[0])
        saved = self.rpi.receive(rx.take())
        rx.confirmed(saved["batch_id"], "A", saved["stored_ids"])
        return rx.outgoing()[0]

    def test_reverse_commit_receipts_with_partial_overlap(self):
        self.record("RUN_OPENED")
        for _ in range(16):
            self.record("INHIBIT")
        tx, rx = History(EDGE), History(SERVER)
        old = self.publish(tx, rx)
        new = self.publish(tx, rx)
        old_ids = set(old.read(SERVER)["stored_ids"])
        new_ids = set(new.read(SERVER)["stored_ids"])
        self.assertEqual(len(old_ids & new_ids), 15)
        self.assertEqual(self.agv.stats()["pending_count"], 17)
        self.assertEqual(self.agv.maintain(), 0)
        tx.enqueue(new)
        self.assertEqual(self.agv.apply_receipt(tx.take()), 16)
        self.assertEqual(self.agv.stats()["pending_count"], 1)
        tx.enqueue(old)
        remaining = tx.take()
        self.assertEqual(set(remaining["stored_ids"]), old_ids - new_ids)
        self.assertEqual(self.agv.apply_receipt(remaining), 1)
        self.assertEqual(self.agv.progress("A")["confirmed_ranges"], [[1, 17]])
        self.assertEqual(self.rpi.db.execute("SELECT count(*) FROM items").fetchone()[0], 17)
        self.assertFalse(tx.pending)

    def test_expired_and_restarted_batch_does_not_delete_unconfirmed_item(self):
        item = self.record("RUN_OPENED")
        self.record("RUN_ENDED")
        tx, rx = History(EDGE, clock=lambda: self.now), History(SERVER)
        first = self.publish(tx, rx)
        self.now += RECEIPT_TIMEOUT_S
        tx.enqueue(first)
        with self.assertRaises(ValueError):
            tx.take()
        self.assertEqual(self.agv.maintain(), 0)
        self.reboot_agv()
        self.reboot_rpi()
        tx, rx = History(EDGE), History(SERVER)
        current = self.publish(tx, rx)
        tx.enqueue(first)
        with self.assertRaises(ValueError):
            tx.take()
        self.assertEqual(self.agv.stats()["pending_count"], 2)
        tx.enqueue(current)
        receipt = tx.take()
        self.assertIn(item, receipt["stored_ids"])
        self.assertEqual(self.agv.apply_receipt(receipt), 2)
        self.assertEqual(self.agv.stats()["pending_count"], 0)
        self.assertEqual(self.rpi.db.execute("SELECT count(*) FROM items").fetchone()[0], 2)


class Handoff(unittest.TestCase):
    def test_old_worker_result_cannot_reply_on_reconnected_link(self):
        console = Console()
        worker = HistoryWorker(console, None, Event())
        packet = Packet.make("log/batch", batch("same", "x"))
        console.link(True)
        for _ in range(2):
            self.assertTrue(console.receive(packet))
            self.assertFalse(worker.inbox())
            console.link(False)
            console.link(True)
        self.assertTrue(console.receive(packet))
        self.assertFalse(worker.inbox())
        for _ in range(2):
            worker.done.put((worker.work.get_nowait(), ["x"]))
            self.assertFalse(worker.inbox())
        worker.done.put((worker.work.get_nowait(), []))
        receipt, = worker.inbox()
        self.assertEqual(receipt.read(SERVER)["retry_ids"], ["x"])
        self.assertFalse(worker.inflight)

    def test_control_pump_stops_issuing_batches_at_capacity(self):
        now = 0
        tx = History(EDGE, clock=lambda: now)
        edge = SimpleNamespace(history=tx)
        worker = SimpleNamespace(inbox=lambda: [])
        storage = DemoStorage(None, "B", Event())
        sent = []
        for i in range(HISTORY_LIMIT):
            storage.batches.put_nowait(batch(str(i), str(i)))
            exchange_history(edge, worker, storage, sent.append, True)
        self.assertFalse(storage.allow_batch.is_set())
        storage.batches.put_nowait(batch("later", "x"))
        exchange_history(edge, worker, storage, sent.append, True)
        self.assertEqual(len(sent), HISTORY_LIMIT)
        self.assertEqual(storage.batches.qsize(), 1)
        now += RECEIPT_TIMEOUT_S
        exchange_history(edge, worker, storage, sent.append, True)
        self.assertEqual(sent[-1].read(EDGE)["batch_id"], "later")
        self.assertTrue(storage.allow_batch.is_set())
        exchange_history(edge, worker, storage, sent.append, False)
        self.assertFalse(storage.allow_batch.is_set())
