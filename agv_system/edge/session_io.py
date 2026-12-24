"""4A storage owner and 3A history transfer for the motor-double sessions."""
from queue import Empty, Queue
from sqlite3 import Error as SQLiteError
from threading import Event
from time import monotonic

from agv_system.control import Fault
from agv_system.storage import AGVStore, StorageError
from agv_system.transport.history import HISTORY_LIMIT


class DrivePort:
    """Adapt AgvAdapter's Controller.step contract to the public 2B step."""
    def __init__(self, drive):
        self.drive = drive

    def step(self, _now, *events):
        return self.drive.step(*events).result


def drain(queue):
    while True:
        try:
            yield queue.get_nowait()
        except Empty:
            return


class SessionStorage:
    """Own the AGV SQLite store on a different thread than MotorDouble."""
    def __init__(self, root, boot, shutdown):
        self.root, self.boot_id, self.shutdown = root, boot, shutdown
        self.boot, self.records, self.locks = Queue(), Queue(), Queue()
        self.batches, self.receipts, self.replies = Queue(1), Queue(HISTORY_LIMIT), Queue()
        self.allow_batch = Event()
        self.stats = {}
        self.recent_run = None

    def run(self):
        try:
            with AGVStore(self.root, create=not self.root.exists()) as store:
                self.boot.put(store.boot_report(self.boot_id, checks_ok=True, zero_confirmed=False))
                next_batch = next_stats = maintain = 0
                while True:
                    closing = self.shutdown.is_set()
                    for lock in drain(self.locks):
                        self.replies.put(store.store_lock(lock))
                    for record in drain(self.records):
                        store.record(record)
                    for receipt in drain(self.receipts):
                        store.apply_receipt(receipt)
                        next_batch = 0
                    if closing:
                        break
                    now = monotonic()
                    if now >= maintain:
                        store.maintain(limit=16)
                        maintain = now + 1
                    if now >= next_stats:
                        self.stats = store.stats()
                        next_stats = now + .2
                    if now >= next_batch and self.allow_batch.is_set() and self.batches.empty():
                        batch = (store.next_batch(self.recent_run) if self.recent_run else None)
                        if batch is None:
                            batch = store.next_batch()
                        if batch:
                            self.batches.put_nowait(batch)
                        next_batch = now + (.75 if batch else .08)
                    self.shutdown.wait(.02)
        except (StorageError, SQLiteError, OSError) as exc:
            self.stats = {"last_error": str(exc), "can_open_run": False}
            self.replies.put(Fault("DEMO_STORAGE_ERROR"))


def exchange_history(edge, history, storage, receive, online):
    """Shared 4B/7C pump. Never block control or discard durable records."""
    for receipt in history.inbox():
        if online:
            edge.receive(receipt)
    pump_history(edge, storage, receive, online)


def pump_history(edge, storage, receive, online):
    """Relay packets between the edge store and the active MQTT link."""
    tx = edge.history
    if not storage.receipts.full():
        try:
            receipt = tx.take()
        except ValueError:
            edge.drops["BAD_RECEIPT"] += 1
        else:
            if receipt:
                storage.receipts.put_nowait(receipt)
    if online and tx.has_capacity():
        # Withdraw the grant before consuming the sole queued batch.
        storage.allow_batch.clear()
        try:
            batch = storage.batches.get_nowait()
        except Empty:
            pass
        else:
            tx.send_batch(batch)
    if online and tx.has_capacity():
        storage.allow_batch.set()
    else:
        storage.allow_batch.clear()
    if online:
        for packet in tx.outgoing():
            receive(packet)
