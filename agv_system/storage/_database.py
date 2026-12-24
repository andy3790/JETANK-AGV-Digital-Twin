"""Single-writer, directory-wide accounting for the two independent spools."""

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import shutil
import sqlite3
import time

KiB = 1024
MiB = 1024 * KiB
PAGE = KiB
# Small, bounded metadata operations. Larger bodies add a separate reservation.
WRITE_MARGIN = 32 * KiB
RECOVERY_MARGIN = 32 * KiB


class StorageError(Exception):
    """No positive storage acknowledgement may follow this error."""


class CapacityError(StorageError):
    pass


class Conflict(StorageError):
    pass


@dataclass(frozen=True)
class Limits:
    budget_bytes: int
    optional_pct: int = 80
    compact_pct: int = 90
    hold_pct: int = 95
    min_free_bytes: int = 16 * MiB
    max_file_bytes: int = 8 * MiB

    def __post_init__(self):
        if not 0 < self.optional_pct < self.compact_pct < self.hold_pct <= 100:
            raise ValueError("thresholds must increase")
        if self.budget_bytes <= 0 or min(self.max_file_bytes, self.min_free_bytes) < 0:
            raise ValueError("invalid byte limit")

    def stage(self, used):
        for percent, name in ((self.hold_pct, "HOLD"), (self.compact_pct, "COMPACT"),
                              (self.optional_pct, "NO_OPTIONAL")):
            if used * 100 >= self.budget_bytes * percent:
                return name
        return "NORMAL"


def directory_bytes(path):
    """Apparent lengths, including unknown files, hidden files and SQLite sidecars."""
    total = 0
    with os.scandir(path) as entries:
        for entry in entries:
            if entry.is_symlink():
                raise StorageError("links are not supported in the data directory")
            if entry.is_dir():
                total += directory_bytes(entry.path)
            else:
                total += entry.stat().st_size
    return total


_SCHEMA = """
CREATE TABLE settings(
    singleton INTEGER PRIMARY KEY CHECK(singleton=1), role TEXT, device TEXT,
    locked INTEGER NOT NULL DEFAULT 0, lock_request TEXT,
    active TEXT, last_confirmed REAL, compacted INTEGER DEFAULT 0,
    omissions INTEGER DEFAULT 0
);
CREATE TABLE runs(
    run_id TEXT PRIMARY KEY, environment_id TEXT, map_version TEXT,
    high INTEGER NOT NULL DEFAULT 0, final_seq INTEGER,
    outcome TEXT, prefix INTEGER NOT NULL DEFAULT 0,
    omissions INTEGER NOT NULL DEFAULT 0, loss_first TEXT, loss_last TEXT
);
CREATE TABLE items(
    item_id TEXT PRIMARY KEY, run_id TEXT NOT NULL REFERENCES runs, seq INTEGER NOT NULL,
    event_id TEXT UNIQUE, digest TEXT NOT NULL, source_hash TEXT,
    body BLOB, size INTEGER NOT NULL, file_size INTEGER, created REAL NOT NULL,
    UNIQUE(run_id,seq)
);
CREATE TABLE outbox(
    item_id TEXT PRIMARY KEY REFERENCES items ON DELETE CASCADE,
    batch_id TEXT, attempts INTEGER NOT NULL DEFAULT 0, retry_at REAL NOT NULL DEFAULT 0,
    warning TEXT, confirmed REAL
);
CREATE INDEX ready ON outbox(confirmed, retry_at);
CREATE INDEX batches ON outbox(batch_id);
CREATE TABLE cache(run_id TEXT PRIMARY KEY, summary BLOB NOT NULL, completed REAL NOT NULL);
CREATE TABLE windows(
    run_id TEXT, boot_id TEXT, metric TEXT, start_ms INTEGER, width_ms INTEGER,
    first_ms INTEGER, last_ms INTEGER, count INTEGER, total REAL, low REAL, high REAL,
    created REAL, PRIMARY KEY(run_id,boot_id,metric,start_ms)
);
"""


def _exclusive(file):
    # OS releases the advisory lock even on an unclean exit.
    if os.name == "nt":
        import msvcrt
        msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)


def _sync_directory(path):
    if os.name == "posix":
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


class Database:
    def __init__(self, root, device_id, role, limits, clock=time.time, *, create=False):
        self.root = Path(root).resolve()
        self.files = self.root / "files"
        self.device_id = device_id
        self.role = role
        self.limits = limits
        self.clock = clock
        self.last_error = None
        self.checkpoint = None
        self.db = None
        if create:
            self.root.mkdir(parents=True, exist_ok=True)
        self._owner = (self.root / "owner.lock").open("a+b")
        try:
            _exclusive(self._owner)
            self._open(create)
        except BaseException:
            self.close()
            raise

    def _open(self, create):
        path = self.root / "spool.sqlite"
        if create:
            if any(self.root.glob("spool.sqlite*")):
                raise Conflict("refusing to initialize over an existing store")
            self._reserve(160 * KiB)
            self.files.mkdir(exist_ok=True)
        elif not path.is_file() or not path.stat().st_size or not self.files.is_dir():
            raise StorageError("missing store, lock state unknown")
        else:
            # WAL recovery may recreate the shared-memory file.
            if not Path(str(path) + "-shm").exists():
                self._reserve(32 * KiB)
        # The writer runs on the storage worker. Give short monitoring queries a
        # chance to release their WAL read lock before TRUNCATE reports busy.
        db = self.db = sqlite3.connect(path, isolation_level=None, timeout=.015)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA temp_store=MEMORY")
        if create:
            db.execute(f"PRAGMA page_size={PAGE}")
            db.execute("PRAGMA auto_vacuum=INCREMENTAL")
        if db.execute("PRAGMA journal_mode=WAL").fetchone()[0] != "wal":
            raise StorageError("WAL unavailable")
        db.execute("PRAGMA synchronous=FULL")
        db.execute("PRAGMA wal_autocheckpoint=0")
        db.execute("PRAGMA cache_spill=OFF")
        if db.execute("PRAGMA page_size").fetchone()[0] != PAGE:
            raise StorageError("unexpected page size")
        db.execute(f"PRAGMA max_page_count={self.limits.budget_bytes // PAGE}")
        if create:
            db.executescript("BEGIN IMMEDIATE;\n" + _SCHEMA)
            db.execute("INSERT INTO settings(singleton,role,device) VALUES(1,?,?)",
                       (self.role, self.device_id))
            db.commit()
        settings = self._settings()
        if settings["role"] != self.role or settings["device"] != self.device_id:
            raise Conflict("store belongs to another device or role")
        self._checkpoint()

    def _settings(self):
        row = self.db.execute("SELECT * FROM settings WHERE singleton=1").fetchone()
        if not row or row["locked"] not in (0, 1):
            raise StorageError("invalid settings or lock state")
        return row

    def _reserve(self, amount):
        if (directory_bytes(self.root) + amount > self.limits.budget_bytes or
                shutil.disk_usage(self.root).free < amount + self.limits.min_free_bytes):
            raise CapacityError("directory budget or minimum free space")

    def _checkpoint(self):
        try:
            self.checkpoint = tuple(self.db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone())
        except sqlite3.Error as exc:
            self.last_error = str(exc)
            self.checkpoint = None

    @contextmanager
    def _write(self, extra=0, file_bytes=0, *, reclaim=False, ordinary_stats=False):
        """Only local, bounded writes. Never hold this transaction across a remote call."""
        db = self.db
        try:
            if not self.checkpoint or self.checkpoint[0]:
                self._checkpoint()
                if not self.checkpoint or self.checkpoint[0]:
                    raise StorageError("WAL checkpoint blocked")
            reserve = WRITE_MARGIN + 2 * extra + (0 if reclaim else RECOVERY_MARGIN)
            self._reserve(reserve + file_bytes)
            before = db.execute("PRAGMA page_count").fetchone()[0]
            db.execute("BEGIN IMMEDIATE")
            try:
                yield db
                # File staging is already counted. Allow for both database growth
                # and the WAL copies, including frame headers, before COMMIT.
                growth = max(0, db.execute("PRAGMA page_count").fetchone()[0] - before)
                if ordinary_stats and self.limits.stage(directory_bytes(self.root) + growth * PAGE) == "HOLD":
                    raise CapacityError("statistics would enter HOLD")
                self._reserve(max(reserve, WRITE_MARGIN + growth * (2 * PAGE + 24)))
                db.commit()
            except BaseException:
                if db.in_transaction:
                    db.rollback()
                raise
        except (sqlite3.Error, OSError, StorageError) as exc:
            self.last_error = str(exc)
            raise
        self._checkpoint()

    def _stage_file(self, item_id, descriptor, data):
        if (not isinstance(data, bytes) or len(data) != descriptor["size"]
                or hashlib.sha256(data).hexdigest() != descriptor["sha256"]):
            raise Conflict("attachment size or hash mismatch")
        temp = self.files / (item_id + ".part")
        final = self.files / (item_id + ".blob")
        try:
            with temp.open("xb") as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            with temp.open("rb") as stream:
                checksum = hashlib.file_digest(stream, "sha256").hexdigest()
            if temp.stat().st_size != len(data) or checksum != descriptor["sha256"]:
                raise StorageError("file verification failed")
            temp.replace(final)
            _sync_directory(self.files)
        finally:
            temp.unlink(missing_ok=True)

    def attachment(self, item_id):
        row = self.db.execute("SELECT file_size,body FROM items WHERE item_id=?", (item_id,)).fetchone()
        if not row or row["file_size"] is None or row["body"] is None:
            raise KeyError(item_id)
        return (self.files / (item_id + ".blob")).read_bytes()

    def close(self):
        try:
            if self.db is not None:
                self.db.close()
                self.db = None
        finally:
            self._owner.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
