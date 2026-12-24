"""IO adapters for the separately scheduled control, history and video paths."""
from queue import Empty, Full, Queue
from sqlite3 import Error as SQLiteError
from threading import Thread
from time import monotonic

from agv_system.storage import RPiStore, StorageError
from agv_system.transport import MqttLink, SERVER
from agv_system.transport.history import HISTORY_LIMIT


class HistoryWorker:
    def __init__(self, console, root, shutdown, *, create=False, sync=None):
        self.console, self.root, self.shutdown = console, root, shutdown
        self.sync = sync
        self.create = create
        self.work, self.done = Queue(HISTORY_LIMIT), Queue(HISTORY_LIMIT)
        self.inflight = {}
        self.generation = None

    def inbox(self):
        # Only run on the control owner. SQLite and attachment/remote IO stay outside.
        with self.console.lock:
            history = self.console.control.history
            if self.generation != history.generation:
                self.inflight.clear()
                self.generation = history.generation
            while history.inbox and not self.work.full() and history.has_capacity():
                try:
                    batch = history.take()
                except ValueError:
                    continue
                key = batch["batch_id"], batch["run_id"]
                if key in self.inflight:
                    continue
                self.inflight[key] = batch
                self.work.put_nowait(batch)
            history.inbox.clear()  # Remaining unacknowledged batches stay at the AGV.
            while True:
                try:
                    batch, ids = self.done.get_nowait()
                except Empty:
                    return history.outgoing()
                key = batch["batch_id"], batch["run_id"]
                # The SQLite worker returns the same object it took. A commit
                # from a previous connection cannot answer a newer submission.
                if self.inflight.get(key) is batch:
                    history.confirmed(*key, ids)
                    del self.inflight[key]

    def run(self):
        try:
            with RPiStore(self.root, create=self.create) as store:
                self._run(store)
        except (StorageError, SQLiteError, OSError) as exc:
            self.console.storage_status(None, None, error=str(exc))

    def _run(self, store):
        reconciled = None
        refresh = maintain = 0
        while not self.shutdown.is_set():
            try:
                batch = self.work.get(timeout=.025)
            except Empty:
                batch = None
            if batch:
                try:
                    result = store.receive(batch, remote=self.sync) if self.sync else store.receive(batch)
                    ids = result["stored_ids"]
                except (StorageError, SQLiteError, OSError, ValueError) as exc:
                    self.console.storage_status(None, None, error=str(exc))
                    ids = []
                while not self.shutdown.is_set():
                    try:
                        self.done.put((batch, ids), timeout=.05)
                        break
                    except Full:
                        continue
            now = monotonic()
            if self.sync:
                try:
                    self.sync.tick(store)
                except (StorageError, SQLiteError, OSError, ValueError) as exc:
                    self.console.storage_status(None, None, error=str(exc))
                    reconciled = None
            if now < refresh:
                continue
            refresh = now + .15
            context = self.console.storage_context()
            try:
                if context is None:
                    store.disconnected()
                    reconciled = None
                elif context != reconciled:
                    _, _, run, environment, version, last_run = context
                    if not run and last_run and store.progress(last_run)["final_seq"] is None:
                        raise StorageError("이전 작업 종료 기록 대기")
                    store.reconcile(run, environment, version)
                    reconciled = context
                if now >= maintain:
                    store.maintain(limit=16)
                    maintain = now + 2
                stats = store.stats()
                if self.sync:
                    stats["cloud"] = self.sync.status()
                opened = False
                run_id = store.active_run
                if run_id:
                    progress = store.progress(run_id)
                    stats["missing_ranges"] = progress["missing_ranges"]
                    opened = (progress["final_seq"] is None and progress["high"] > 0
                              and not any(lo == 1 for lo, _ in progress["missing_ranges"]))
                self.console.storage_status(context, stats, opened=opened)
            except (StorageError, SQLiteError, OSError, KeyError, ValueError) as exc:
                self.console.storage_status(None, None, error=str(exc.args[0] if exc.args else exc))
                reconciled = None


def video_loop(console, receiver, shutdown):
    while not shutdown.is_set():
        try:
            frame = receiver.pull()
        except (OSError, EOFError, ValueError):
            shutdown.wait(.08)
        else:
            if frame is not None:
                console.offer_video(frame)
            shutdown.wait(.025)


def mqtt_loop(console, history, shutdown, *, host, port):
    """Use the local demo broker. Reconnect starts with a clean link."""
    while not shutdown.is_set():
        link = None
        try:
            link = MqttLink(SERVER, host, port, demo=True)
            console.link(True)
            while not shutdown.is_set():
                for packet in link.poll():
                    console.receive(packet)
                for packet in console.outgoing():
                    link.publish(packet)
                for receipt in history.inbox():
                    link.publish(receipt)
                shutdown.wait(.003)
            for packet in console.outgoing():
                link.publish(packet)
            link.close()
        except (OSError, RuntimeError, ValueError):
            # No browser action or outbound packet is replayed after a network error.
            pass
        finally:
            console.link(False)
            if link is not None:
                link.abort()
        shutdown.wait(.5)


def start_worker(target, *args, **kwargs):
    thread = Thread(target=target, args=args, kwargs=kwargs, daemon=True)
    thread.start()
    return thread
