"""One cloud worker and bounded handoff to the existing SQLite owner."""
from collections import OrderedDict
from queue import Empty, Queue
from time import monotonic

from .firestore import connect, failure
from .remote import UploadResult, transfer

TIMEOUT = 24
CAPACITY = 128
CACHE_SECONDS = 120


class CloudSync:
    def __init__(self, factory=connect, clock=monotonic):
        self.factory, self.clock = factory, clock
        self.jobs, self.results = Queue(1), Queue(1)
        self.verified = OrderedDict()
        self.probes = {}
        self.current = None
        self.next_try = self.failures = 0
        self.warning = None
        self.prefer_probe = False

    def run(self, shutdown):
        """Only this thread creates the SDK client or touches the network."""
        remote = None
        while not shutdown.is_set():
            try:
                job = self.jobs.get(timeout=.15)
            except Empty:
                continue
            key = job if isinstance(job, str) else job.item["item_id"]
            try:
                if remote is None:
                    remote = self.factory()
                if isinstance(job, str):
                    match = remote.lookup(key)
                    result = UploadResult(key, match, None if match else "UNVERIFIED_DUPLICATE")
                else:
                    result = transfer(remote, job)
            except Exception as exc:
                result = UploadResult(key, None, failure(exc))
            if result.warning in {"CONFIG", "AUTH"}:
                remote = None
            self.results.put_nowait(result)

    def lookup(self, item_id):
        """A compressed duplicate can be acknowledged only with remote evidence.

        On a cache miss the AGV keeps its record until a later retransmission.
        The storage owner must never wait on a cloud read to receive a new run.
        """
        entry = self.verified.get(item_id)
        if entry and self.clock() < entry[0]:
            return entry[1]
        if len(self.probes) < CAPACITY and self.current != item_id:
            self.probes[item_id] = None
        return None

    def _finish(self, store, result, now):
        probe = isinstance(self.current, str)
        self.current = None
        self.warning = result.warning
        if result.warning in {"AUTH", "QUOTA", "OFFLINE", "CONFIG", "REMOTE_ERROR"}:
            self.failures = min(self.failures + 1, 7)
            floor = {"AUTH": 30, "QUOTA": 60, "CONFIG": 30}.get(result.warning, 1)
            self.next_try = now + max(floor, min(60, 2 ** (self.failures - 1)))
        else:
            self.failures = 0
        if not probe:
            store.finish_upload(result)
        if result.fingerprint and not result.warning:
            self.verified[result.item_id] = (now + CACHE_SECONDS, result.fingerprint)
            if len(self.verified) > CAPACITY:
                self.verified.popitem(last=False)

    def tick(self, store):
        """Called only on the history owner. Never replace an overdue SDK thread."""
        now = self.clock()
        if self.current is not None:
            try:
                result = self.results.get_nowait()
            except Empty:
                if now >= self.deadline and not self.expired:
                    job = self.current
                    key = job if isinstance(job, str) else job.item["item_id"]
                    self.expired = True
                    try:
                        self._finish(store, UploadResult(key, None, "OFFLINE"), now)
                    finally:
                        self.current = job  # consume and discard its eventual reply
                return
            if self.expired:
                self.current = None
            else:
                self._finish(store, result, now)
        if now < self.next_try:
            return
        if self.probes and self.prefer_probe:
            job = None
        else:
            job = store.next_upload()
        if job is None and self.probes:
            job = next(iter(self.probes))
            del self.probes[job]
        if job is not None:
            self.prefer_probe = not isinstance(job, str)
            self.current, self.deadline, self.expired = job, now + TIMEOUT, False
            self.jobs.put_nowait(job)

    def status(self):
        return dict(busy=self.current is not None and not self.expired, warning=self.warning)
