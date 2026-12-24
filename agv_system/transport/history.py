"""Explicit 4A handoff. No storage, deletion or acknowledgement on PUBACK."""
from collections import OrderedDict, deque
from dataclasses import dataclass
from time import monotonic

from .contract import DEVICE, Packet, EDGE, SERVER, identifier, uint


HISTORY_LIMIT = 16
RECEIPT_TIMEOUT_S = 30


@dataclass
class _Pending:
    # The wire receipt must partition the original batch. Only items still
    # assigned to this batch may be forwarded to the durable store.
    original: set[str]
    active: set[str]
    deadline: float


def _ids(values):
    if (type(values) is not list or not all(map(identifier, values))
            or len(set(values)) != len(values)):
        raise ValueError("invalid item IDs")
    return set(values)


def _batch_ids(batch):
    if (batch.get("device_id") != DEVICE or not identifier(batch.get("run_id"))
            or not identifier(batch.get("batch_id")) or type(batch.get("items")) is not list
            or not batch["items"]):
        raise ValueError("invalid batch")
    for item in batch["items"]:
        if (type(item) is not dict or not uint(item.get("seq"))
                or not identifier(item.get("kind")) or "occurred_at" not in item
                or "payload" not in item):
            raise ValueError("invalid item")
    return _ids([item.get("item_id") for item in batch["items"]])


class History:
    """Use on a separate worker. Caller owns durable backlog and retry policy."""

    def __init__(self, role, *, clock=monotonic):
        self.role = role
        self.clock = clock
        self.inbox = deque(maxlen=HISTORY_LIMIT)
        self.pending = {}
        self.outbox = OrderedDict()
        self.generation = 0

    def reset(self):
        """Discard link-local state only. SQLite owns retryable items."""
        self.generation += 1
        self.pending.clear()
        self.inbox.clear()
        self.outbox.clear()

    def enqueue(self, packet):
        if len(self.inbox) >= HISTORY_LIMIT:
            return False
        self.inbox.append(packet)
        return True

    def _forget(self, key):
        del self.pending[key]
        self.outbox.pop(key, None)

    def _expire(self):
        now = self.clock()
        if self.role == EDGE:
            for key, entry in list(self.pending.items()):
                if entry.deadline <= now:
                    self._forget(key)
        return now

    def has_capacity(self):
        """Check before asking SQLite to assign a new batch ID."""
        self._expire()
        # EDGE queued packets are already pending. SERVER replies replace
        # an in-flight commit until the network worker drains them.
        replies = len(self.outbox) if self.role == SERVER else 0
        return len(self.pending) + replies < HISTORY_LIMIT

    def send_batch(self, batch):
        if self.role != EDGE:
            raise PermissionError
        ids = _batch_ids(batch)
        packet = Packet.make("log/batch", batch)
        key = batch["batch_id"], batch["run_id"]
        now = self._expire()
        previous = self.pending.get(key)
        if previous and (previous.original != ids or previous.active != ids):
            raise ValueError("batch ID conflict")

        # Check capacity before retiring anything. A partially replaced batch
        # still needs its slot for the other items on the original receipt.
        overlap = [(k, entry) for k, entry in self.pending.items()
                   if k[1] == key[1] and entry.active & ids]
        if len(self.pending) >= HISTORY_LIMIT and not any(e.active <= ids for _, e in overlap):
            raise BufferError("history window full")
        for old, entry in overlap:
            entry.active.difference_update(ids)
            if not entry.active:
                self._forget(old)
        self.pending[key] = _Pending(ids, ids.copy(), now + RECEIPT_TIMEOUT_S)
        self.outbox[key] = packet

    def take(self):
        """Return next validated batch or receipt. Does not acknowledge anything."""
        self._expire()
        if not self.inbox:
            return None
        if self.role == SERVER and not self.has_capacity():
            raise BufferError("history window full")
        packet = self.inbox.popleft()
        data = packet.read(EDGE if self.role == SERVER else SERVER)
        if self.role == SERVER:
            ids = _batch_ids(data)
            key = data["batch_id"], data["run_id"]
            if key in self.pending and self.pending[key] != ids:
                raise ValueError("batch ID conflict")
            self.pending[key] = ids
        else:
            if (data.get("device_id", DEVICE) != DEVICE
                    or not all(identifier(data.get(k)) for k in ("batch_id", "run_id"))):
                raise ValueError("invalid receipt")
            key = data["batch_id"], data["run_id"]
            stored, retry = _ids(data.get("stored_ids")), _ids(data.get("retry_ids"))
            entry = self.pending.get(key)
            if not entry or stored & retry or stored | retry != entry.original:
                raise ValueError("unmatched receipt")
            for field in ("stored_ids", "retry_ids"):
                data[field] = [item for item in data[field] if item in entry.active]
            self._forget(key)
        return data

    def confirmed(self, batch_id, run_id, stored_ids):
        """Called only by 4A after durable commit. Unconfirmed IDs require retry."""
        if self.role != SERVER:
            raise PermissionError
        ids = self.pending[batch_id, run_id]
        stored = _ids(stored_ids)
        if not stored <= ids:
            raise ValueError("unknown stored ID")
        self.outbox[batch_id, run_id] = Packet.make("log/receipt", dict(
            batch_id=batch_id, run_id=run_id, stored_ids=stored_ids,
            retry_ids=sorted(ids - stored)))
        del self.pending[batch_id, run_id]

    def outgoing(self):
        self._expire()
        return [self.outbox.popitem(last=False)[1]] if self.outbox else []
