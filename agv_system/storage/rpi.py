"""Local history receiver and asynchronous upload queue, separate from live control."""

import hashlib
import json

from ._database import CapacityError, Conflict, Limits, MiB, directory_bytes
from ._spool import IO_ERRORS, Spool
from ._wire import CRITICAL, END, digest, encode, identifier, validate_batch, validate_item
from .remote import FirebaseAdapter, RemoteError, Upload, UploadResult, transfer


class RPiStore(Spool):
    def __init__(self, root, device_id="AGV_01", limits=Limits(512 * MiB), **options):
        super().__init__(root, identifier(device_id), "RPI", limits, **options)
        self._inflight = None

    def disconnected(self):
        self.verified = False

    def reconcile(self, run_id, environment_id=None, map_version=None):
        """Use freshly verified AGV state only. History never calls this method."""
        self.verified = False
        current = self.active_run
        if current and current != run_id:
            if self._run(current)["final_seq"] is None:
                raise Conflict("await previous end or interruption boundary")
        if run_id is not None:
            if identifier(run_id).startswith("@boot:"):
                raise Conflict("reserved run ID")
            identifier(environment_id)
            row = self._run(run_id)
            if row and (row["final_seq"] is not None or (row["environment_id"] is not None and
                        (row["environment_id"], row["map_version"]) != (environment_id, map_version))):
                raise Conflict("ended run or environment mismatch")
        elif environment_id is not None or map_version is not None:
            raise Conflict("idle state with a run context")
        if current != run_id:
            with self._write() as db:
                if run_id:
                    if not row:
                        self._new_run(run_id, environment_id, map_version)
                    elif row["environment_id"] is None:
                        db.execute("UPDATE runs SET environment_id=?,map_version=? WHERE run_id=?",
                                   (environment_id, map_version, run_id))
                db.execute("UPDATE settings SET active=?", (run_id,))
        self.verified = True

    def receive(self, message, *, files=None, remote: FirebaseAdapter | None = None):
        """Each stored_id is returned only after its independent commit or duplicate check."""
        validate_batch(self.device_id, message)
        run = message["run_id"]
        stored, retry, reasons = [], [], {}
        for item in message["items"]:
            key = item["item_id"]
            try:
                validate_item(self.device_id, run, item)
                self._receive_one(run, item, (files or {}).get(key), remote)
            except (*IO_ERRORS, RemoteError) as exc:
                retry.append(key)
                reasons[key] = type(exc).__name__
                self.last_error = str(exc)
            else:
                stored.append(key)
        return dict(batch_id=message["batch_id"], run_id=run, stored_ids=stored,
                    retry_ids=retry, reasons=reasons, stage=self.stage)

    def _receive_one(self, run, item, data, remote):
        key, seq, kind = item["item_id"], item["seq"], item["kind"]
        payload = item["payload"]
        row = self._run(run)
        if row and self._archived(row, seq):
            # A sequence or a cached run summary cannot attest to this payload.
            stored = remote.lookup(key) if remote is not None else None
            if stored is None:
                raise RemoteError("UNVERIFIED_DUPLICATE")
            if stored != digest(item):
                raise Conflict("item ID conflict")
            return
        existing = self.db.execute("SELECT * FROM items WHERE item_id=?", (key,)).fetchone()
        if existing:
            if existing["digest"] != digest(item):
                raise Conflict("item ID conflict")
            if existing["file_size"] is not None and existing["body"] is not None:
                if hashlib.sha256(self.attachment(key)).hexdigest() != payload["file"]["sha256"]:
                    raise Conflict("stored attachment damaged")
            return
        if row and ((row["final_seq"] is not None and seq >= row["final_seq"])
                    or (kind in END and (seq < row["high"] or row["final_seq"] is not None))):
            raise Conflict("inconsistent final sequence")
        if kind == "RUN_OPENED" and seq != 1:
            raise Conflict("opening sequence")
        if kind not in ("STATS", "ATTACHMENT") and not run.startswith("@boot:"):
            identifier(payload.get("environment_id"))
            if row and row["environment_id"] is not None and (
                    row["environment_id"], row["map_version"]) != (
                    payload["environment_id"], payload.get("map_version")):
                raise Conflict("history context mismatch")
        file_size = payload.get("file", {}).get("size", 0)
        if kind == "ATTACHMENT" and (file_size > self.limits.max_file_bytes or
                self.limits.stage(directory_bytes(self.root) + file_size) in ("COMPACT", "HOLD")):
            raise CapacityError("large transfers paused")
        if kind == "STATS" and self.stage == "HOLD":
            raise CapacityError("statistics held")
        with self._write(len(encode(item)), file_size, reclaim=kind in CRITICAL,
                         ordinary_stats=kind == "STATS") as db:
            if not row:
                self._new_run(run, payload.get("environment_id"), payload.get("map_version"))
            elif row["environment_id"] is None and payload.get("environment_id"):
                db.execute("UPDATE runs SET environment_id=?,map_version=? WHERE run_id=?",
                           (payload["environment_id"], payload.get("map_version"), run))
            self._insert(run, item, data=data)
            if "possible_loss" in payload:
                loss = payload["possible_loss"]
                self._loss(run, payload["possible_loss_count"], loss[0], loss[-1])
            if "omitted_stats" in payload:
                self._loss(run, payload["omitted_stats"]["count"])

    def next_upload(self) -> Upload | None:
        """One upload at a time. The worker can be lost without leaving a stuck lease."""
        if self._inflight is not None:
            return None
        row = self.db.execute("""
            SELECT i.* FROM items i JOIN outbox o USING(item_id)
            WHERE confirmed IS NULL AND retry_at<=? ORDER BY created,i.rowid LIMIT 1
        """, (self.clock(),)).fetchone()
        if not row:
            return None
        data = None
        if row["file_size"] is not None:
            try:
                data = self.attachment(row["item_id"])
            except OSError as exc:
                # Still probe for a completed remote object after a lost response.
                self.last_error = str(exc)
        self._inflight = row["item_id"]
        return Upload(self.device_id, row["run_id"], json.loads(row["body"]), data, row["digest"])

    def finish_upload(self, result: UploadResult):
        key = result.item_id
        if self._inflight != key or key is None:
            raise Conflict("unmatched upload result")
        self._inflight = None
        with self._write(reclaim=True) as db:
            row = db.execute("""
                SELECT digest,attempts FROM items JOIN outbox USING(item_id) WHERE item_id=?
            """, (key,)).fetchone()
            if not result.warning and result.fingerprint == row["digest"]:
                return bool(self._confirm(key))
            delay = min(3600, 2 ** min(row["attempts"], 12))
            db.execute("""
                UPDATE outbox SET attempts=attempts+1,retry_at=?,warning=? WHERE item_id=?
            """, (self.clock() + delay, result.warning or "UNCONFIRMED", key))
            return False

    def upload_one(self, remote: FirebaseAdapter):
        """Synchronous convenience for local tests, never call on the control loop."""
        job = self.next_upload()
        if job is None:
            return None
        try:
            result = transfer(remote, job)
        except Exception:
            self._inflight = None
            raise
        return self.finish_upload(result)
