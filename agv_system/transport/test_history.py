"""Adversarial delivery order at the 3A/4A boundary, without sockets or storage."""
import unittest

from agv_system.transport import DEVICE, EDGE, SERVER, Packet
from agv_system.transport.history import History, HISTORY_LIMIT, RECEIPT_TIMEOUT_S
from agv_system.transport.test_transport import LinkFixture


def batch(key, *items, run="A"):
    return dict(device_id=DEVICE, batch_id=key, run_id=run,
                items=[dict(item_id=item, seq=i, kind="event", occurred_at=1, payload={})
                       for i, item in enumerate(items, 1)])


def ack(key, stored, retry=(), run="A"):
    return Packet.make("log/receipt", dict(batch_id=key, run_id=run,
                                         stored_ids=list(stored), retry_ids=list(retry)))


class ReceiptWindow(unittest.TestCase):
    def setUp(self):
        self.now = 0
        self.tx = History(EDGE, clock=lambda: self.now)

    def take(self, packet):
        self.assertTrue(self.tx.enqueue(packet))
        return self.tx.take()

    def test_fifty_cycles_of_twenty_sends(self):
        for renew in (False, True):
            for i in range(50):
                item = str(i)
                for j in range(20):
                    key = f"{i}-{j if renew else 0}"
                    self.tx.send_batch(batch(key, item))
                    self.assertEqual(len(self.tx.pending), 1)
                    self.assertEqual(self.tx.outgoing()[0].read(EDGE)["batch_id"], key)
                if renew:
                    with self.assertRaises(ValueError):
                        self.take(ack(f"{i}-0", [item]))
                self.assertEqual(self.take(ack(key, [item]))["stored_ids"], [item])
                self.assertFalse(self.tx.pending)
                with self.assertRaises(ValueError):
                    self.take(ack(key, [item]))

    def test_partial_overlap_requires_full_wire_partition_in_both_orders(self):
        for reverse in (False, True):
            self.tx.send_batch(batch("old", "a", "b", "c"))
            self.tx.outgoing()
            self.tx.send_batch(batch("new", "b", "d"))
            self.tx.outgoing()
            # Even the superseded item b must be accounted for on the wire.
            for invalid in (ack("old", ["a"], ["c"]), ack("old", ["a", "b"], ["b", "c"]),
                            ack("old", ["a", "b", "c"], run="other")):
                with self.assertRaises(ValueError):
                    self.take(invalid)
            self.assertEqual(len(self.tx.pending), 2)
            replies = [ack("old", ["a", "b"], ["c"]), ack("new", ["d"], ["b"])]
            if reverse:
                replies.reverse()
            results = {r["batch_id"]: r for r in map(self.take, replies)}
            self.assertEqual(results["old"]["stored_ids"], ["a"])
            self.assertEqual(results["old"]["retry_ids"], ["c"])
            self.assertEqual(results["new"]["stored_ids"], ["d"])
            self.assertEqual(results["new"]["retry_ids"], ["b"])
            self.assertFalse(self.tx.pending)

    def test_queued_supersession_is_scoped_to_run(self):
        for run in ("A", "B"):
            self.tx.send_batch(batch("same", "a", run=run))
        for i in range(1000):
            self.tx.send_batch(batch(str(i), "a"))
            self.assertEqual((len(self.tx.pending), len(self.tx.outbox)), (2, 2))
        self.assertEqual(self.tx.outgoing()[0].read(EDGE), batch("same", "a", run="B"))
        self.assertEqual(self.tx.outgoing()[0].read(EDGE), batch("999", "a"))
        self.assertEqual(self.take(ack("same", ["a"], run="B"))["run_id"], "B")
        self.assertEqual(self.take(ack("999", ["a"]))["run_id"], "A")

    def test_full_window_does_not_evict_independent_items(self):
        self.tx.send_batch(batch("first", "a", "b"))
        for i in range(1, HISTORY_LIMIT):
            self.tx.send_batch(batch(str(i), str(i)))
        self.assertFalse(self.tx.has_capacity())
        with self.assertRaises(BufferError):
            self.tx.send_batch(batch("partial", "a"))
        with self.assertRaises(ValueError):
            self.tx.send_batch(batch("first", "different"))
        with self.assertRaises(BufferError):
            self.tx.send_batch(batch("other", "x"))
        self.tx.send_batch(batch("replacement", "1"))
        self.assertEqual(len(self.tx.outbox), HISTORY_LIMIT)
        self.assertEqual(self.take(ack("first", ["a", "b"]))["stored_ids"], ["a", "b"])
        self.assertTrue(self.tx.has_capacity())
        self.assertEqual(len(self.tx.outbox), HISTORY_LIMIT - 1)

    def test_expire_before_receipt_or_transmission(self):
        self.tx.send_batch(batch("first", "a"))
        self.tx.outgoing()
        self.tx.send_batch(batch("queued", "b"))
        self.now = RECEIPT_TIMEOUT_S - .01
        self.tx.send_batch(batch("last", "c"))
        self.now = RECEIPT_TIMEOUT_S
        with self.assertRaises(ValueError):
            self.take(ack("first", ["a"]))
        self.assertEqual(self.tx.outgoing()[0].read(EDGE), batch("last", "c"))
        self.assertFalse(self.tx.outgoing())
        self.assertEqual(self.take(ack("last", ["c"]))["stored_ids"], ["c"])

    def test_receiver_queues_only_one_window_of_commits_and_replies(self):
        rx = History(SERVER)
        for i in range(HISTORY_LIMIT):
            rx.enqueue(Packet.make("log/batch", batch(str(i), str(i))))
            rx.take()
            rx.confirmed(str(i), "A", [str(i)])
        rx.enqueue(Packet.make("log/batch", batch("next", "z")))
        with self.assertRaises(BufferError):
            rx.take()
        self.assertEqual(rx.outgoing()[0].read(SERVER)["batch_id"], "0")
        self.assertEqual(rx.take()["batch_id"], "next")
        self.assertFalse(rx.has_capacity())


class LinkReset(LinkFixture, unittest.TestCase):
    def test_full_inboxes_reject_new_packets_and_disconnect_clears_history(self):
        tx, rx = self.edge.history, self.server.history
        tx.send_batch(batch("b", "i"))
        for adapter, packet in ((self.edge, ack("b", ["i"])),
                                (self.server, Packet.make("log/batch", batch("b", "i")))):
            for _ in range(HISTORY_LIMIT):
                self.assertTrue(adapter.receive(packet))
            self.assertFalse(adapter.receive(packet))
        rx.take()
        self.edge.disconnected(10)
        self.server.disconnected()
        for h in (tx, rx):
            self.assertFalse(h.pending or h.inbox or h.outbox)
        self.edge.prepare()
        self.edge.connected(20)
        self.assertTrue(self.edge.receive(ack("b", ["i"])))
        with self.assertRaises(ValueError):
            tx.take()
