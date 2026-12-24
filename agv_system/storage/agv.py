"""AGV persistence adapter for the public control records and lock requests."""

from dataclasses import asdict
import hashlib
import json
import math
import uuid

from agv_system.control import BootReport, LockResult, LockWrite, Record

from ._database import CapacityError, Conflict, Limits, MiB, directory_bytes
from ._spool import IO_ERRORS, Spool
from ._wire import (BATCH_BYTES, CRITICAL, END, batch, digest, encode, identifier, make_item,
                    validate_receipt)


class AGVStore(Spool):
    def __init__(self, root, device_id="AGV_01", limits=Limits(128 * MiB), **options):
        super().__init__(root, identifier(device_id), "AGV", limits, **options)
        self.boot_id = None
        self._lock_seq = 0
        self._lock_failed = False
        self._interrupted = None
        self._failed = {}
        self._peer_compact = False
        self._boot_retries = {}
        self._last_boot_event = -1

    def boot_report(self, boot_id, *, checks_ok, zero_confirmed) -> BootReport:
        """Once per controller startup. Feed its INTERRUPTED record back through record()."""
        if self.boot_id is not None:
            raise Conflict("already booted")
        self.boot_id = identifier(boot_id)
        try:
            row = self._settings()
            self._interrupted = row["active"]
            locked = bool(row["locked"])
            self.verified = True
        except IO_ERRORS as exc:
            self.last_error = str(exc)
            locked = None
        return BootReport(locked, checks_ok, zero_confirmed, self._interrupted)

    def can_open_run(self, run_id=None):
        return (self.verified and not self._lock_failed and not self._settings()["locked"]
                and super().can_open_run(run_id))

    def store_lock(self, request: LockWrite) -> LockResult:
        key = request.request_id
        boot, _, number = key.rpartition(":lock:")
        if (not self.verified or boot != self.boot_id or not number.isascii()
                or not number.isdigit() or len(number) > 19 or type(request.locked) is not bool):
            return LockResult(key, False)
        seq = int(number)
        if seq <= 0 or str(seq) != number or seq < self._lock_seq:
            return LockResult(key, False)
        self._lock_seq = seq  # Fence late unlocks even if this write fails.
        try:
            row = self._settings()
            if row["lock_request"] == key:
                return LockResult(key, bool(row["locked"]) == request.locked)
            with self._write(reclaim=True) as db:
                db.execute("UPDATE settings SET locked=?,lock_request=?", (int(request.locked), key))
        except IO_ERRORS as exc:
            self._lock_failed = True
            self.last_error = str(exc)
            return LockResult(key, False)
        self._lock_failed = False
        return LockResult(key, True)

    def _active(self, run_id):
        if not self.verified or self._interrupted or run_id != self.active_run or run_id is None:
            raise Conflict("no matching active run")
        return self._run(run_id)

    def record(self, event: Record):
        """Return the durable item ID. Retrying the same source event is idempotent."""
        if not self.verified or event.boot_id != self.boot_id:
            raise Conflict("wrong controller boot")
        if event.type in ("STATS", "ATTACHMENT"):
            raise Conflict("reserved type")
        run = event.run_id if event.run_id is not None else "@boot:" + self.boot_id
        payload = asdict(event)
        source = digest(payload)
        existing = self.db.execute("SELECT item_id,source_hash FROM items WHERE event_id=?",
                                   (event.event_id,)).fetchone()
        if existing:
            if existing["source_hash"] != source:
                raise Conflict("event ID conflict")
            return existing["item_id"]
        if event.run_id is None:
            # 2A produces increasing <boot>:event:<n> IDs in one controller
            # lifetime. A compacted source retry must not get a fresh sequence.
            cached = self._boot_retries.get(event.event_id)
            if cached:
                if cached[0] != source:
                    raise Conflict("event ID conflict")
                return cached[1]
            prefix = self.boot_id + ":event:"
            suffix = identifier(event.event_id).removeprefix(prefix)
            number = None
            if event.event_id.startswith(prefix) and suffix.isascii() and suffix.isdigit():
                number = int(suffix)
                if number <= self._last_boot_event:
                    raise Conflict("stale boot event outside retry window")
        opening = event.type == "RUN_OPENED"
        if opening:
            if not self.can_open_run(event.run_id) or not event.run_id:
                raise Conflict("run admission held")
            identifier(event.environment_id)
        elif event.type == "INTERRUPTED":
            if not self._interrupted or self._interrupted != run:
                raise Conflict("no interrupted run")
            old = self._run(run)
            payload.update(environment_id=old["environment_id"], map_version=old["map_version"])
        elif event.run_id is not None:
            active = self._active(run)
            if (event.environment_id, event.map_version) != (active["environment_id"], active["map_version"]):
                raise Conflict("environment change during run")
        if event.type == "RUN_ENDED" and (not event.run_id or event.reason != "ZERO_CONFIRMED"):
            raise Conflict("missing stop confirmation")
        try:
            if event.type in END:
                try:
                    flushed = self.flush_stats(run)
                except CapacityError:
                    flushed = False
                if not flushed:
                    # Do not consume the terminal reserve expanding ordinary windows.
                    row = self.db.execute("""
                        SELECT min(first_ms),max(last_ms),sum(count) FROM windows WHERE run_id=?
                    """, (run,)).fetchone()
                    if row[2]:
                        payload["omitted_stats"] = dict(first_ms=row[0], last_ms=row[1], count=row[2])
            key = self._save_event(event, run, payload, source, opening)
        except Conflict:
            raise
        except IO_ERRORS as exc:
            self.last_error = str(exc)
            if not opening:
                # Bounded even if the medium stays full. The range is a possible
                # loss interval, not an assertion that every ID in it was lost.
                first, last, count = self._failed.get(run, (event.event_id, None, 0))
                self._failed[run] = (first, event.event_id, count + (event.event_id != last))
            raise
        if event.type == "INTERRUPTED":
            self._interrupted = None
        if event.run_id is None:
            if number is not None:
                self._last_boot_event = number
            self._boot_retries[event.event_id] = (source, key)
            if len(self._boot_retries) > 32:
                del self._boot_retries[next(iter(self._boot_retries))]
        self._failed.pop(run, None)
        return key

    def _save_event(self, event, run, payload, source, opening):
        first, last, count = self._failed.get(run, (None, None, 0))
        if event.event_id in (first, last):
            count -= 1
        if count:
            payload["possible_loss"] = list(dict.fromkeys([first, last]))
            payload["possible_loss_count"] = count
        with self._write(len(encode(payload)) + 1024, reclaim=event.type in CRITICAL) as db:
            if opening:
                self._new_run(run, event.environment_id, event.map_version)
                db.execute("UPDATE settings SET active=?", (run,))
            elif event.run_id is None and not self._run(run):
                self._new_run(run, None, None)
            if count:
                self._loss(run, count, first, last)
            if "omitted_stats" in payload:
                self._loss(run, payload["omitted_stats"]["count"])
                db.execute("DELETE FROM windows WHERE run_id=?", (run,))
            current = self._run(run)
            seq = current["high"] + 1
            if event.type in END:
                payload["summary"] = dict(
                    run_id=run, last_seq=seq, outcome=event.type, environment_id=current["environment_id"],
                    map_version=current["map_version"], omissions=current["omissions"],
                    loss_first=current["loss_first"], loss_last=current["loss_last"],
                    completed_at=self.clock(),
                    stop_result="ZERO_CONFIRMED" if event.type == "RUN_ENDED" else "UNKNOWN")
                db.execute("UPDATE settings SET active=NULL")
            item = make_item(self.device_id, run, seq, event.type, event.occurred_ms, payload)
            return self._insert(run, item, source_hash=source)

    def attach(self, run_id, occurred_ms, data: bytes):
        run = self._active(run_id)
        if (self.stage != "NORMAL" or len(data) > self.limits.max_file_bytes or
                self.limits.stage(directory_bytes(self.root) + len(data)) != "NORMAL"):
            raise CapacityError("optional file held")
        descriptor = dict(size=len(data), sha256=hashlib.sha256(data).hexdigest())
        item = make_item(self.device_id, run_id, run["high"] + 1, "ATTACHMENT", occurred_ms,
                         dict(boot_id=self.boot_id, file=descriptor))
        with self._write(len(encode(item)), len(data)):
            return self._insert(run_id, item, data=data)

    def sample(self, run_id, metric, occurred_ms, value):
        """Aggregate ordinary observations before assigning immutable transport IDs."""
        self._active(run_id)
        identifier(metric)
        if (type(occurred_ms) is not int or occurred_ms < 0
                or type(value) not in (int, float) or not math.isfinite(value)):
            raise ValueError("invalid sample")
        if self.stage == "HOLD":
            raise CapacityError("statistics held")
        with self._write(ordinary_stats=True) as db:
            db.execute("""
                INSERT INTO windows VALUES(?,?,?,?,1000,?,?,1,?,?,?,?)
                ON CONFLICT(run_id,boot_id,metric,start_ms) DO UPDATE SET
                first_ms=min(first_ms,excluded.first_ms), last_ms=max(last_ms,excluded.last_ms),
                count=count+1, total=total+excluded.total,
                low=min(low,excluded.low), high=max(high,excluded.high)
            """, (run_id, self.boot_id, metric, occurred_ms // 1000 * 1000,
                  occurred_ms, occurred_ms, value, value, value, self.clock()))
        self._compact_stats()

    def _compact_stats(self):
        while True:
            stage = self.stage
            if stage == "HOLD" or (stage != "COMPACT" and not self._peer_compact):
                return
            group = self.db.execute("""
                SELECT run_id,boot_id,metric,start_ms/10000*10000 AS start FROM windows
                WHERE width_ms=1000 LIMIT 1
            """).fetchone()
            if not group:
                return
            run, boot, metric, start = group
            with self._write(reclaim=True) as db:
                where = "run_id=? AND boot_id=? AND metric=? AND start_ms BETWEEN ? AND ?"
                args = (run, boot, metric, start, start + 9999)
                row = db.execute("""
                    SELECT min(first_ms),max(last_ms),sum(count),sum(total),min(low),max(high),
                           min(created),count(*) FROM windows WHERE """ + where, args).fetchone()
                db.execute("DELETE FROM windows WHERE " + where, args)
                db.execute("INSERT INTO windows VALUES(?,?,?,?,10000,?,?,?,?,?,?,?)",
                           (run, boot, metric, start, *tuple(row)[:-1]))
                db.execute("UPDATE settings SET compacted=compacted+?", (row[-1] - 1,))

    def flush_stats(self, run_id, *, before_ms=None) -> bool:
        """Return False when eligible windows are deferred to protect the HOLD reserve."""
        self._compact_stats()
        while True:
            row = self.db.execute("""
                SELECT rowid,* FROM windows WHERE run_id=? AND (? IS NULL OR start_ms+width_ms<=?)
                ORDER BY start_ms LIMIT 1
            """, (run_id, before_ms, before_ms)).fetchone()
            if not row:
                return True
            if self.stage == "HOLD":
                return False
            seq = self._run(run_id)["high"] + 1
            payload = {k: row[k] for k in row.keys() if k not in ("rowid", "created")}
            item = make_item(self.device_id, run_id, seq, "STATS", row["first_ms"], payload)
            with self._write(len(encode(item)), ordinary_stats=True) as db:
                self._insert(run_id, item)
                db.execute("DELETE FROM windows WHERE rowid=?", (row["rowid"],))

    def maintain(self, limit=64):
        cleaned = super().maintain(limit)
        self._compact_stats()
        return cleaned

    def stats(self):
        result = super().stats()
        count, oldest = self.db.execute("""
            SELECT count(*),min(created) FROM windows
        """).fetchone()
        ids = [key for first, last, _ in self._failed.values() for key in (first, last)]
        result.update(staged_windows=count, staged_oldest_at=oldest,
                      possible_loss_ids=list(dict.fromkeys(ids)),
                      possible_loss_count=sum(n for _, _, n in self._failed.values()),
                      locked=None if self._lock_failed or not self.verified else bool(self._settings()["locked"]))
        return result

    def next_batch(self, run_id=None):
        where = "confirmed IS NULL AND (? IS NULL OR run_id=?)"
        rows = self.db.execute("""
            SELECT run_id,body FROM items i JOIN outbox o USING(item_id) WHERE """ + where + """
            ORDER BY attempts,created,i.rowid LIMIT 16
        """, (run_id, run_id)).fetchall()
        if not rows:
            return None
        run = rows[0]["run_id"]
        message = batch(uuid.uuid4().hex, self.device_id, run, [])
        for row in rows:
            if row["run_id"] != run:
                continue
            message["items"].append(json.loads(row["body"]))
            if len(encode(message)) > BATCH_BYTES:
                message["items"].pop()
                break
        with self._write(reclaim=True) as db:
            db.executemany("UPDATE outbox SET batch_id=?,attempts=attempts+1 WHERE item_id=?",
                           [(message["batch_id"], i["item_id"]) for i in message["items"]])
        return message

    def apply_receipt(self, receipt):
        validate_receipt(self.device_id, receipt)
        ids = {r[0] for r in self.db.execute("""
            SELECT item_id FROM items JOIN outbox USING(item_id)
            WHERE run_id=? AND batch_id=? AND confirmed IS NULL
        """, (receipt["run_id"], receipt["batch_id"]))}
        # Optional backpressure from the receiver affects unsealed windows only.
        if ids.intersection(receipt["stored_ids"] + receipt["retry_ids"]):
            self._peer_compact = receipt.get("stage") in ("COMPACT", "HOLD")
        matched = ids.intersection(receipt["stored_ids"])
        if not matched:
            return 0
        with self._write(reclaim=True):
            return sum(self._confirm(key) for key in matched)
