"""The uploader has no broker, control, SQLite or cloud credentials."""

from copy import deepcopy
from dataclasses import dataclass
import hashlib
from typing import Protocol

from ._wire import digest


class RemoteError(Exception):
    """Adapters should distinguish AUTH, QUOTA, OFFLINE and ID_CONFLICT."""


@dataclass(frozen=True)
class Upload:
    device_id: str
    run_id: str
    item: dict
    data: bytes | None
    fingerprint: str


@dataclass(frozen=True)
class UploadResult:
    item_id: str
    fingerprint: str | None
    warning: str | None = None


class FirebaseAdapter(Protocol):
    def lookup(self, item_id: str) -> str | None:
        """Return canonical item SHA-256 only when document AND any object are durable."""

    def put(self, job: Upload) -> None:
        """Idempotent fixed-path write. Reject existing divergent contents."""


def transfer(remote: FirebaseAdapter, job: Upload) -> UploadResult:
    """Run in an upload worker. A successful put alone is never a confirmation."""
    key = job.item["item_id"]
    try:
        if digest(job.item) != job.fingerprint:
            raise RemoteError("ID_CONFLICT")
        stored = remote.lookup(key)
        if stored is None:
            file = job.item["payload"].get("file")
            if file and (job.data is None or len(job.data) != file["size"]
                         or hashlib.sha256(job.data).hexdigest() != file["sha256"]):
                raise RemoteError("FILE_INVALID")
            remote.put(job)
            stored = remote.lookup(key)
        if stored is None:
            raise RemoteError("UNCONFIRMED")
        if stored != job.fingerprint:
            raise RemoteError("ID_CONFLICT")
        return UploadResult(key, stored)
    except RemoteError as exc:
        return UploadResult(key, None, str(exc) or "REMOTE_ERROR")
    except OSError:
        return UploadResult(key, None, "OFFLINE")


class LocalFirebase:
    """Process-local test double. Keep this object alive across simulated RPi restarts."""

    def __init__(self):
        self.documents = {}
        self.failure = None
        self.put_count = 0

    def lookup(self, item_id):
        if self.failure:
            raise RemoteError(self.failure)
        saved = self.documents.get(item_id)
        return saved.fingerprint if saved else None

    def put(self, job):
        key = job.item["item_id"]
        if self.lookup(key) not in (None, job.fingerprint):
            raise RemoteError("ID_CONFLICT")
        self.put_count += 1
        self.documents[key] = deepcopy(job)
