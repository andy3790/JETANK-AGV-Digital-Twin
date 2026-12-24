"""v1.1 log/batch and log/receipt are UTF-8 JSON. No file contents on MQTT."""

import hashlib
import json
import re

from ._database import Conflict

BATCH_BYTES = 32 * 1024
HEX = re.compile("[0-9a-f]{64}")
END = ("RUN_ENDED", "INTERRUPTED")
CRITICAL = (*END, "FAULT", "INHIBIT", "STOP_LOCKED", "STOPPING")


def encode(obj):
    return json.dumps(obj, allow_nan=False, separators=(",", ":"), ensure_ascii=False,
                      sort_keys=True).encode("utf-8")


def digest(obj):
    return hashlib.sha256(encode(obj)).hexdigest()


def identifier(value):
    if not isinstance(value, str) or not value or len(value.encode()) > 256:
        raise Conflict("invalid identifier")
    return value


def item_id(device_id, run_id, seq):
    return digest([device_id, run_id, "AGV", seq])


def make_item(device_id, run_id, seq, kind, occurred_at, payload):
    return dict(item_id=item_id(device_id, run_id, seq), seq=seq,
                kind=kind, occurred_at=occurred_at, payload=payload)


def validate_item(device, run, item):
    if not isinstance(item, dict) or set(item) != {"item_id", "seq", "kind", "occurred_at", "payload"}:
        raise Conflict("invalid log item")
    seq = item["seq"]
    payload = item["payload"]
    kind = identifier(item["kind"])
    if (type(seq) is not int or not 0 < seq < 2**63 or item["item_id"] != item_id(device, run, seq)
            or type(item["occurred_at"]) is not int or item["occurred_at"] < 0
            or not isinstance(payload, dict)):
        raise Conflict("wrong item scope, sequence or time")
    boot = identifier(payload.get("boot_id"))
    if kind == "ATTACHMENT":
        file = payload.get("file")
        if (not isinstance(file, dict) or type(file.get("size")) is not int or file["size"] < 0
                or not isinstance(file.get("sha256"), str) or not HEX.fullmatch(file["sha256"])):
            raise Conflict("bad file descriptor")
    elif "file" in payload:
        raise Conflict("unexpected file")
    if kind == "STATS":
        if payload.get("run_id") != run or payload.get("width_ms") not in (1000, 10000):
            raise Conflict("invalid statistics")
    elif kind != "ATTACHMENT":
        identifier(payload.get("event_id"))
        if (payload.get("type") != kind or payload.get("occurred_ms") != item["occurred_at"]
                or "run_id" not in payload or (payload["run_id"] or "@boot:" + boot) != run):
            raise Conflict("event context mismatch")
        if payload["run_id"] is not None:
            identifier(payload.get("environment_id"))
        if payload.get("map_version") is not None:
            identifier(payload["map_version"])
        if kind in END or kind == "RUN_OPENED":
            if run.startswith("@boot:"):
                raise Conflict("invalid run boundary")
    if "possible_loss" in payload or "possible_loss_count" in payload:
        loss = payload.get("possible_loss")
        count = payload.get("possible_loss_count")
        if (not isinstance(loss, list) or not 1 <= len(loss) <= 2
                or type(count) is not int or not 0 < count < 2**63):
            raise Conflict("invalid loss interval")
        for value in loss:
            identifier(value)
    if "omitted_stats" in payload:
        gap = payload["omitted_stats"]
        if (kind not in END or not isinstance(gap, dict) or type(gap.get("count")) is not int
                or not 0 < gap["count"] < 2**63):
            raise Conflict("invalid statistics gap")
    if kind in END:
        summary = payload.get("summary")
        if (not isinstance(summary, dict) or summary.get("last_seq") != seq
                or type(summary.get("completed_at")) not in (int, float)
                or summary.get("run_id") != run or summary.get("outcome") != kind
                or (kind == "RUN_ENDED" and summary.get("stop_result") != "ZERO_CONFIRMED")):
            raise Conflict("invalid end boundary")


def batch(batch_id, device_id, run_id, items):
    return dict(batch_id=batch_id, device_id=device_id, run_id=run_id, items=items)


def validate_batch(device_id, message):
    if (not isinstance(message, dict) or message.get("device_id") != device_id
            or len(encode(message)) > BATCH_BYTES):
        raise Conflict("wrong device or oversized log batch")
    identifier(message.get("batch_id"))
    identifier(message.get("run_id"))
    items = message.get("items")
    if not isinstance(items, list) or not items:
        raise Conflict("expected nonempty items")
    ids = [identifier(i.get("item_id")) for i in items if isinstance(i, dict)]
    if len(ids) != len(items) or len(set(ids)) != len(items):
        raise Conflict("invalid or repeated IDs in batch")


def validate_receipt(device_id, receipt):
    if (not isinstance(receipt, dict) or receipt.get("device_id", device_id) != device_id
            or len(encode(receipt)) > BATCH_BYTES):
        raise Conflict("wrong receipt scope")
    identifier(receipt.get("batch_id"))
    identifier(receipt.get("run_id"))
    stored, retry = receipt.get("stored_ids"), receipt.get("retry_ids")
    if not isinstance(stored, list) or not isinstance(retry, list):
        raise Conflict("expected storage receipt")
    ids = [identifier(value) for value in stored + retry]
    if len(set(ids)) != len(ids):
        raise Conflict("ambiguous receipt")
