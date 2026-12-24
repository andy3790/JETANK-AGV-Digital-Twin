"""Read-only Phase 10 sampling, also usable on Jetson host Python 3.6."""
import argparse
import json
from pathlib import Path
from sqlite3 import connect, OperationalError
from time import monotonic, sleep


def rss(pid):
    try:
        with open("/proc/{}/status".format(pid)) as f:
            return next(int(line.split()[1]) for line in f if line.startswith("VmRSS:"))
    except (OSError, StopIteration):
        return None


def disk(root):
    try:
        return sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
    except OSError:
        return None


def reader(root):
    return connect((root / "spool.sqlite").resolve().as_uri() + "?mode=ro",
                   uri=True, timeout=0, isolation_level=None)


def boundary(db, key):
    # Include the compressed prefix. A missing row alone never proves delivery.
    row = db.execute("""
        SELECT high,final_seq,prefix,omissions,outcome,
               (SELECT count(*) FROM items WHERE run_id=r.run_id
                    AND seq>r.prefix AND seq<=r.final_seq),
               EXISTS(SELECT 1 FROM items WHERE run_id=r.run_id AND seq>r.final_seq),
               (SELECT count(*) FROM items i JOIN outbox o USING(item_id)
                WHERE i.run_id=r.run_id AND i.seq>r.prefix AND o.confirmed IS NOT NULL)
        FROM runs r WHERE run_id=?""", (key,)).fetchone()
    if not row:
        return None
    high, final, prefix, loss, outcome, stored, extra, confirmed = row
    # items has a unique (run_id, seq). Never let an out-of-range row fill a hole.
    complete = bool(final and 0 <= prefix <= final and outcome and high == final
                    and final == prefix + stored and loss == 0 and not extra)
    return dict(high=high, final=final, omissions=loss, outcome=outcome,
                saved=complete, confirmed=complete and final == prefix + confirmed)


def observe(root, seconds, pids):
    db = reader(root)
    try:
        start = monotonic()
        initial = {r[0] for r in db.execute("SELECT run_id FROM runs")}
        data = dict(samples=[], runs={}, busy=0)
        next_sample = start
        while monotonic() - start < seconds:
            now = monotonic()
            t = round((now - start) * 1000)
            if now >= next_sample:
                data["samples"].append(dict(ms=t, rss_kib=[rss(p) for p in pids],
                                            bytes=disk(root)))
                next_sample = now + .5
            try:
                for key, in db.execute("SELECT run_id FROM runs WHERE environment_id='mat'").fetchall():
                    if key in initial:
                        continue
                    run = data["runs"].setdefault(key, dict(first_ms=t))
                    if "confirmed_ms" in run:
                        continue
                    state = boundary(db, key)
                    run["state"] = state
                    if state and state["saved"]:
                        run.setdefault("saved_ms", t)
                    if state and state["confirmed"]:
                        run["confirmed_ms"] = t
            except OperationalError:
                data["busy"] += 1
            sleep(.04)
        return data
    finally:
        db.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("seconds", type=int)
    p.add_argument("pid", type=int, nargs="+")
    args = p.parse_args()
    if not 1 <= args.seconds <= 300:
        p.error("sample for 1 to 300 seconds")
    print(json.dumps(observe(args.root, args.seconds, args.pid)))
