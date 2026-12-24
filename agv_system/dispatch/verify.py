"""Cross-check the three-run browser rehearsal against the read-only 4A RPi spool."""

import argparse
import hashlib
import json
from pathlib import Path
import sqlite3


def check(ok, message):
    if not ok:
        raise ValueError(message)


def verify(store, evidence):
    raw = evidence.read_bytes()
    screens = json.loads(raw)
    check([v["phase"] for v in screens] == [
        "ARRIVED", "CANCELLED", "ABORTED", "ALTERNATIVE", "LEG_COMPLETE", "ARRIVED"
    ], "wrong phase order")
    check(screens[2]["reason"] == "UNREACHABLE" and screens[3]["blocked"] == ["JB"],
          "missing refusal or block")
    check(all(v["zero_confirmed"] and v["audit"]["duplicates"] == v["audit"]["unapproved"] == 0
              for v in screens), "output or duplicate violation")
    check([v["audit"]["missions"] for v in screens] == [1, 2, 2, 3, 4, 5], "unexpected mission count")
    check(screens[-1]["audit"]["nonzero"] > 0, "no motion tested")
    path = (store / "rpi" / "spool.sqlite").resolve()
    db = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
    runs = {}
    try:
        for rid, seq, body in db.execute("SELECT run_id,seq,body FROM items ORDER BY seq"):
            if not rid.startswith("@"):
                rows = runs.setdefault(rid, [])
                check(seq == len(rows) + 1, "non-contiguous RPi log")
                rows.append(json.loads(body))
    finally:
        db.close()
    check(len(runs) == 3, "expected a fresh three-run demo store")
    acquired, outcomes, blocks = [], {}, []
    for rows in runs.values():
        check(rows[0]["kind"] == "RUN_OPENED" and rows[-1]["kind"] == "RUN_ENDED",
              "unfinished run")
        for item in rows:
            kind, p = item["kind"], item["payload"]
            mid = p["mission_id"]
            if kind == "ACQUIRING":
                acquired.append(mid)
            elif kind == "SEGMENT_BLOCKED":
                blocks.append((mid, p["segment_id"]))
            elif kind.startswith("MOVE_TO_AREA_"):
                check(p["zero_confirmed"] and p["stop_request_id"] and p["physical_stop"] == "UNKNOWN",
                      "missing stop evidence")
                check(mid not in outcomes, "duplicate mission outcome")
                outcomes[mid] = kind.removeprefix("MOVE_TO_AREA_"), p["segment_id"]
    check(len(acquired) == len(set(acquired)) == 5 and set(acquired) == outcomes.keys(),
          "acquisitions do not match terminal outcomes")
    check(blocks == [(screens[3]["mission"], "JB")], "wrong blocked mission")
    expected = [("COMPLETED", "JB"), ("CANCELLED", "JB"), ("ABORTED", "JB"),
                ("COMPLETED", "JK"), ("COMPLETED", "KB")]
    completed = [v for v in screens if v["mission"]]
    check({v["mission"] for v in completed} == outcomes.keys() and
          [(v["outcome"], v["segment"]) for v in completed] == expected and
          [outcomes[v["mission"]] for v in completed] == expected, "GUI and RPi disagree")
    return dict(runs=len(runs), records=sorted(map(len, runs.values())),
                browser_sha256=hashlib.sha256(raw).hexdigest(), **screens[-1]["audit"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("store", type=Path)
    parser.add_argument("evidence", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.store, args.evidence)))
