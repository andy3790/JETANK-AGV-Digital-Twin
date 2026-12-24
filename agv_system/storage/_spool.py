"""Shared storage lifecycle. Only the destination-specific APIs may confirm an item."""

import hashlib
import json
import sqlite3

from ._database import (PAGE, RECOVERY_MARGIN, WRITE_MARGIN, CapacityError, Conflict, Database,
                        StorageError, directory_bytes, _sync_directory)
from ._wire import BATCH_BYTES, END, HEX, batch, encode, identifier, validate_item

DAY = 86400
IO_ERRORS = (sqlite3.Error, OSError, StorageError)
OPEN_RESERVE = WRITE_MARGIN + RECOVERY_MARGIN + 4096


class Spool(Database):
    verified = False

    def _run(self, run):
        return self.db.execute("SELECT * FROM runs WHERE run_id=?", (run,)).fetchone()

    def _new_run(self, run, environment, version):
        self.db.execute("INSERT INTO runs(run_id,environment_id,map_version) VALUES(?,?,?)",
                        (identifier(run), environment, version))

    @property
    def active_run(self):
        return self._settings()["active"]

    @property
    def stage(self):
        return self.limits.stage(directory_bytes(self.root))

    def can_open_run(self, run_id=None):
        if (not self.verified or self.active_run is not None or self.stage == "HOLD"
                or not self.checkpoint or self.checkpoint[0]):
            return False
        if run_id is not None and (identifier(run_id).startswith("@boot:") or self._run(run_id)):
            return False
        try:
            self._reserve(OPEN_RESERVE)
        except CapacityError:
            return False
        return True

    def _loss(self, run, count, first=None, last=None):
        self.db.execute("UPDATE settings SET omissions=omissions+?", (count,))
        self.db.execute("""
            UPDATE runs SET omissions=omissions+?, loss_first=coalesce(loss_first,?),
                            loss_last=coalesce(?,loss_last) WHERE run_id=?
        """, (count, first, last, run))

    def _insert(self, run, item, *, source_hash=None, data=None):
        """Caller owns the transaction, including any run boundary updates."""
        validate_item(self.device_id, run, item)
        if len(encode(batch("0" * 32, self.device_id, run, [item]))) > BATCH_BYTES:
            raise Conflict("item cannot fit a log batch")
        payload = item["payload"]
        key = item["item_id"]
        body = encode(item)
        file_size = None
        if "file" in payload:
            file_size = payload["file"]["size"]
            if file_size > self.limits.max_file_bytes:
                raise CapacityError("file exceeds per-file limit")
            self._stage_file(key, payload["file"], data)
        self.db.execute("""
            INSERT INTO items(item_id,run_id,seq,event_id,digest,source_hash,body,size,file_size,created)
            VALUES(?,?,?,?,?,?,?,?,?,?)
        """, (key, run, item["seq"], payload.get("event_id"), hashlib.sha256(body).hexdigest(),
              source_hash, body, len(body) + (file_size or 0), file_size, self.clock()))
        self.db.execute("INSERT INTO outbox(item_id) VALUES(?)", (key,))
        self.db.execute("UPDATE runs SET high=max(high,?) WHERE run_id=?", (item["seq"], run))
        if item["kind"] in END:
            self.db.execute("UPDATE runs SET outcome=?,final_seq=? WHERE run_id=?",
                            (item["kind"], item["seq"], run))
        return key

    def _confirm(self, key):
        now = self.clock()
        changed = self.db.execute("""
            UPDATE outbox SET confirmed=?,warning=NULL WHERE item_id=? AND confirmed IS NULL
        """, (now, key)).rowcount
        if changed:
            self.db.execute("UPDATE settings SET last_confirmed=?", (now,))
        return changed

    def _trim_cache(self):
        if self.stage != "NORMAL":
            self.db.execute("DELETE FROM cache")
        else:
            self.db.execute("""
                DELETE FROM cache WHERE completed<=? OR rowid NOT IN
                    (SELECT rowid FROM cache ORDER BY completed DESC,rowid DESC LIMIT 20)
            """, (self.clock() - 7 * DAY,))

    def summaries(self):
        return [json.loads(r[0]) for r in self.db.execute("""
            SELECT summary FROM cache WHERE completed>? ORDER BY completed DESC,rowid DESC LIMIT 20
        """, (self.clock() - 7 * DAY,))]

    def _remove_orphans(self):
        for file in self.files.iterdir():
            if not HEX.fullmatch(file.stem):
                continue
            if file.suffix == ".part" or (file.suffix == ".blob" and not self.db.execute(
                "SELECT 1 FROM items WHERE item_id=? AND body IS NOT NULL AND file_size IS NOT NULL",
                (file.stem,)
            ).fetchone()):
                file.unlink()

    def _clean_one(self, row):
        # A crash after unlink leaves a durable confirmation. Retrying is safe.
        with self._write(reclaim=True) as db:
            key = row["item_id"]
            if row["file_size"] is not None:
                (self.files / (key + ".blob")).unlink(missing_ok=True)
                _sync_directory(self.files)
            item = json.loads(row["body"])
            if item["kind"] in END and self.stage == "NORMAL":
                summary = item["payload"]["summary"]
                completed = min(row["created"], summary["completed_at"])
                db.execute("INSERT INTO cache VALUES(?,?,?)",
                           (row["run_id"], encode(summary), completed))
                self._trim_cache()
            db.execute("UPDATE items SET body=NULL WHERE item_id=?", (key,))

    def _has_ranges(self):
        # Created lazily on the first boot gap. Old or full stores can still
        # open and read the safety lock without a schema write.
        return self.db.execute("""
            SELECT 1 FROM sqlite_master WHERE type='table' AND name='boot_ranges'
        """).fetchone() is not None

    def _archived(self, run, seq):
        if seq <= run["prefix"]:
            return True
        return (seq <= run["high"] and run["run_id"].startswith("@boot:") and self._has_ranges()
                and self.db.execute("""
                    SELECT 1 FROM boot_ranges WHERE run_id=? AND ? BETWEEN first AND last
                """, (run["run_id"], seq)).fetchone() is not None)

    def _archive(self, run, first, last):
        """Replace cleaned rows with one confirmed interval in the same transaction."""
        key = run["run_id"]
        self.db.execute("DELETE FROM items WHERE run_id=? AND seq BETWEEN ? AND ?",
                        (key, first, last))
        # A missing receipt or delayed delivery must not pin all subsequent
        # boot events. Keep just the endpoints until the gap closes.
        if key.startswith("@boot:") and self._has_ranges():
            for left, right in self.db.execute("""
                SELECT first,last FROM boot_ranges WHERE run_id=? AND (last=? OR first=?)
            """, (key, first - 1, last + 1)).fetchall():
                self.db.execute("DELETE FROM boot_ranges WHERE run_id=? AND first=?", (key, left))
                first, last = min(left, first), max(right, last)
        if first == run["prefix"] + 1:
            self.db.execute("UPDATE runs SET prefix=? WHERE run_id=?", (last, key))
        else:
            self.db.execute("""
                CREATE TABLE IF NOT EXISTS boot_ranges(
                    run_id TEXT REFERENCES runs, first INTEGER, last INTEGER,
                    PRIMARY KEY(run_id,first)
                ) WITHOUT ROWID
            """)
            self.db.execute("INSERT INTO boot_ranges VALUES(?,?,?)", (key, first, last))

    def _compress_prefix(self):
        # Boot streams have no END. Their high sequence remains appendable.
        while True:
            run = self.db.execute("""
                SELECT r.*,i.seq AS first FROM runs r JOIN items i USING(run_id)
                WHERE i.body IS NULL AND (r.run_id GLOB '@boot:*' OR
                      (r.final_seq IS NOT NULL AND i.seq=r.prefix+1))
                ORDER BY i.run_id,i.seq LIMIT 1
            """).fetchone()
            if not run:
                return
            last = run["first"] - 1
            for row in self.db.execute("""
                SELECT seq,body IS NULL FROM items WHERE run_id=? AND seq>? ORDER BY seq LIMIT 4
            """, (run["run_id"], last)):
                if row[0] != last + 1 or not row[1]:
                    break
                last = row[0]
            with self._write(reclaim=True):
                self._archive(run, run["first"], last)

    def maintain(self, limit=64):
        """Scheduled off the control loop. Also safe to run after a crash."""
        if not self.checkpoint or self.checkpoint[0]:
            self._checkpoint()
        self._remove_orphans()
        if self.db.execute("SELECT 1 FROM cache LIMIT 1").fetchone():
            with self._write(reclaim=True):
                self._trim_cache()
        rows = self.db.execute("""
            SELECT i.* FROM items i JOIN outbox o USING(item_id)
            WHERE o.confirmed IS NOT NULL AND body IS NOT NULL ORDER BY i.size DESC LIMIT ?
        """, (limit,)).fetchall()
        for row in rows:
            self._clean_one(row)
        self._compress_prefix()
        used = directory_bytes(self.root)
        # A small budget can trip the transaction reserve even below 80%.
        deficit = used + OPEN_RESERVE - self.limits.budget_bytes
        if self.limits.stage(used) != "NORMAL" or deficit > 0:
            for _ in range(max(16, (deficit + PAGE - 1) // PAGE)):
                if not self.db.execute("PRAGMA freelist_count").fetchone()[0]:
                    break
                with self._write(reclaim=True) as db:
                    db.execute("PRAGMA incremental_vacuum(1)").fetchall()
        return len(rows)

    def progress(self, run_id):
        """Ranges are closed intervals. The missing tail is unknown until an end arrives."""
        run = self._run(run_id)
        if not run:
            raise KeyError(run_id)
        confirmed = [[1, run["prefix"]]] if run["prefix"] else []
        missing = []
        last = run["prefix"]
        query = """
            SELECT seq,seq,confirmed IS NOT NULL FROM items JOIN outbox USING(item_id)
            WHERE run_id=:run
        """
        if run_id.startswith("@boot:") and self._has_ranges():
            query += " UNION ALL SELECT first,last,1 FROM boot_ranges WHERE run_id=:run"
        for first, end, ok in self.db.execute(query + " ORDER BY 1", {"run": run_id}):
            if first > last + 1:
                missing.append([last + 1, first - 1])
            if ok:
                if confirmed and confirmed[-1][1] == first - 1:
                    confirmed[-1][1] = end
                else:
                    confirmed.append([first, end])
            last = end
        return dict(run, confirmed_ranges=confirmed, missing_ranges=missing)

    def stats(self):
        settings = self._settings()
        pending, size, oldest = self.db.execute("""
            SELECT count(*),coalesce(sum(size),0),min(created)
            FROM items JOIN outbox USING(item_id) WHERE confirmed IS NULL
        """).fetchone()
        alerts = dict(self.db.execute("""
            SELECT warning,count(*) FROM outbox WHERE warning IS NOT NULL GROUP BY warning
        """))
        used = directory_bytes(self.root)
        return dict(role=self.role, device_id=self.device_id, used_bytes=used,
                    limit_bytes=self.limits.budget_bytes, stage=self.limits.stage(used),
                    pending_count=pending, pending_bytes=size, oldest_pending_at=oldest,
                    last_confirmed_at=settings["last_confirmed"], compacted_count=settings["compacted"],
                    omission_count=settings["omissions"], active_run_id=settings["active"],
                    reconciled=self.verified, can_open_run=self.can_open_run(), warnings=alerts,
                    last_error=self.last_error, wal_checkpoint=self.checkpoint)
