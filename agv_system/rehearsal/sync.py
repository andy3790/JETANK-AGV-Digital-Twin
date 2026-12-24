"""4C broker and 4B console doubles with independently timed storage boundaries."""

import json
from shutil import copytree
import subprocess
import sys
from time import perf_counter_ns, sleep

from agv_system.acceptance.cases import restart
from agv_system.acceptance.rig import Rig, check, denied
from agv_system.storage import AGVStore, Conflict, RPiStore, Limits, transfer

from .metrics import clock_info, distribution, process_sample, write_json
from .receipt_worker import EXIT_AFTER_COMMIT


class MeasuredRig(Rig):
    def __init__(self, root):
        super().__init__(root, [])
        self.fault = None
        self.run = None
        self.events = []
        self.process = []
        self.received = {}
        self.receipt_lost = False

    def __exit__(self, exc_type, exc, tb):
        try:
            return super().__exit__(exc_type, exc, tb)
        finally:
            write_json(self.root / "timeline.json", dict(events=self.events, resources=self.process,
                       control=self.trace, failure=str(exc) if exc else None))

    def vehicle(self, create=False):
        super().vehicle(create)
        commit = self.a.record

        def record(event):
            start = perf_counter_ns()
            item = commit(event)
            end = perf_counter_ns()
            self.mark_time("agv_record", ns=end, processing_ns=end-start,
                           item_id=item, event_type=event.type, record_run=event.run_id)
            if event.type == "RUN_ENDED" and event.run_id == self.run:
                self.first("agv_end", ns=end, final_seq=self.a.progress(self.run)["final_seq"])
            return item

        self.a.record = record

    def mark_time(self, name, *, ns=None, **data):
        ns = perf_counter_ns() if ns is None else ns
        self.events.append(dict(name=name, ns=ns, run=self.run, virtual_ms=self.t, **data))
        return ns

    def first(self, name, **data):
        if not any(e["name"] == name and e["run"] == self.run for e in self.events):
            self.mark_time(name, **data)

    def crash_receiver(self, incoming):
        self.pi.close()
        options = ["-S"] if sys.flags.no_site else []
        launch = perf_counter_ns()
        child = subprocess.run([sys.executable, "-B", *options, "-X", "utf8", "-m",
                                "agv_system.rehearsal.receipt_worker",
                                str(self.pi.root), str(self.wall)],
                               input=json.dumps(incoming), capture_output=True,
                               encoding="utf-8", timeout=20)
        check(child.returncode == EXIT_AFTER_COMMIT, (child.returncode, child.stderr))
        report = json.loads(child.stdout)
        check(launch <= report["ns"] <= perf_counter_ns(), "child clock origin differs")
        self.pi = self.store(RPiStore, False)
        p = self.pi.progress(self.run)
        check(p["outcome"] == "RUN_ENDED", p)
        for item in report["persisted_ids"]:
            self.received[item] = self.received.get(item, 0) + 1
        self.events.append(dict(name="rpi_end", ns=report["ns"], run=self.run,
                                virtual_ms=self.t, final_seq=p["final_seq"]))
        self.events.append(dict(name="rpi_receive", ns=report["ns"], run=self.run,
                                virtual_ms=self.t, batch_run=self.run,
                                processing_ns=report["processing_ns"],
                                count=len(report["persisted_ids"])))
        self.receipt_lost = True
        self.mark_time("rpi_process_exited", exit_code=child.returncode)

    def history(self):
        if self.receipt_lost:
            return
        for _ in range(32):
            batch = self.a.next_batch()
            if not batch:
                return
            final = any(i["payload"].get("type") == "RUN_ENDED" for i in batch["items"])
            if final and self.fault == "record":
                return
            tx, rx = self.edge.history, self.gui.control.history
            tx.send_batch(batch)
            check(self.gui.receive(*tx.outgoing()), "batch rejected")
            incoming = rx.take()
            if final and self.fault == "receipt" and batch["run_id"] == self.run:
                self.crash_receiver(incoming)
                return
            start = perf_counter_ns()
            saved = self.pi.receive(incoming)
            end = perf_counter_ns()
            if batch["run_id"] == self.run:
                p = self.pi.progress(self.run)
                if p["outcome"] == "RUN_ENDED":
                    self.first("rpi_end", ns=end, final_seq=p["final_seq"])
            self.mark_time("rpi_receive", ns=end, processing_ns=end-start,
                           batch_run=batch["run_id"], count=len(saved["stored_ids"]))
            for item in saved["stored_ids"]:
                self.received[item] = self.received.get(item, 0) + 1
            if self.fault == "permanent" and batch["run_id"] == self.run:
                self.receipt_lost = True
                self.mark_time("final_receipt_dropped", ids=saved["stored_ids"])
                return
            rx.confirmed(batch["batch_id"], batch["run_id"], saved["stored_ids"])
            check(self.edge.receive(*rx.outgoing()), "receipt rejected")
            check(self.a.apply_receipt(tx.take()) == len(batch["items"]), saved)
            acknowledged = perf_counter_ns()
            if self.run and batch["run_id"] == self.run:
                p = self.a.progress(self.run)
                if p["final_seq"] and p["confirmed_ranges"] == [[1, p["final_seq"]]]:
                    self.first("agv_final_receipt", ns=acknowledged, final_seq=p["final_seq"])
        raise AssertionError("history did not drain")

    def collect(self, **kwargs):
        try:
            super().collect(**kwargs)
        except Conflict as exc:
            if self.fault != "record" or str(exc) != "await previous end or interruption boundary":
                raise
            self.gui.storage_status(self.gui.storage_context(), None, error=str(exc))
            self.first("rpi_reconcile_wait", reason=str(exc))
        if self.run and any(e["name"] == "end_request" and e["run"] == self.run
                            for e in self.events):
            if self.next_available():
                self.first("gui_next")

    def next_available(self):
        view = self.snapshot()
        state = view["state"] or {}
        return bool(view["current"] and view["owner"] and view["seen"]
                    and view["storage"]["can_open"] and state.get("state") == "STANDBY"
                    and not state.get("run_id") and not view["pending"])

    def await_next(self):
        for _ in range(40):
            if self.next_available():
                return True
            self.tick()
        return False

    def sample(self, label):
        self.process.append(dict(label=label, run=self.run, pc=process_sample(),
                                 agv=self.a.stats(), rpi=self.pi.stats()))

STAGES = ("agv_end", "rpi_end", "agv_final_receipt", "gui_next")


def intervals(events, run, threshold, observed_until=None):
    times = {e["name"]: e["ns"] for e in events if e["run"] == run}
    start = times.get("end_request")
    stages = {name: times.get(name) for name in STAGES}
    delays = {name: (ns-start)/1e6 if ns is not None and start is not None else None
              for name, ns in stages.items()}
    now = observed_until if observed_until is not None else max(times.values(), default=start)
    elapsed = (now-start)/1e6 if start is not None else None
    return dict(stage_ns={"end_request": start, **stages}, latency_ms=delays,
                observed_until_ns=now,
                stage_timeout={s: (ms if ms is not None else elapsed) >= threshold*1000
                               if elapsed is not None else False for s, ms in delays.items()})


def pending(store, run):
    return [dict(row) for row in store.db.execute("""
        SELECT item_id, seq FROM items JOIN outbox USING(item_id)
        WHERE run_id=? AND confirmed IS NULL ORDER BY seq
        """, (run,))]


def describe(g, row, threshold):
    run = row["run"]
    for label, store in (("agv", g.a), ("rpi", g.pi)):
        try:
            row[label] = store.progress(run)
        except KeyError:
            row[label] = None
    a, pi = row["agv"], row["rpi"]
    final = a["final_seq"] if a else None
    unresolved = pending(g.a, run)
    seqs = [r[0] for r in g.pi.db.execute("SELECT seq FROM items WHERE run_id=?", (run,))]
    ids = [r[0] for r in g.pi.db.execute("SELECT item_id FROM items WHERE run_id=?", (run,))]
    row.update(intervals(g.events, run, threshold, perf_counter_ns()))
    expected = set(range(1, final+1)) if final else set()
    missing = sorted(expected.difference(seqs))
    ranges = []
    for seq in sorted(set(seqs)):
        if ranges and ranges[-1][1] == seq-1:
            ranges[-1][1] = seq
        else:
            ranges.append([seq, seq])
    row.update(final_seq=final, pending=unresolved, agv_pending=len(unresolved),
               duplicate_rows=len(seqs)-len(set(seqs)), missing_seq=missing,
               rpi_received_ranges=ranges,
               missing_ranges=pi["missing_ranges"] if pi else None,
               duplicate_deliveries=sum(max(0, g.received.get(item, 0)-1) for item in ids),
               next_allowed=row["stage_ns"]["gui_next"] is not None)
    row["timeout"] = any(row["stage_timeout"].values())
    row["unrecovered"] = (not final or not pi or pi["final_seq"] != final
                          or a["confirmed_ranges"] != [[1, final]] or bool(unresolved or missing)
                          or bool(expected.symmetric_difference(seqs)) or bool(row["duplicate_rows"])
                          or any(ns is None for ns in row["stage_ns"].values()))


def exercise(g, row, timeout, final_wait):
    condition = row["condition"]
    g.auto()
    g.action("STOP")
    g.tick()
    checkpoint = len(g.outputs)
    g.fault = {"normal": None, "end_record_delay": "record"}.get(condition, "receipt")
    g.mark_time("end_request", condition=condition)
    g.action("END_RUN")
    g.tick()
    g.sample("after_end")
    if g.fault == "record":
        denied(lambda: g.action("OPEN_RUN", environment="E", map="v1"))
        deadline = perf_counter_ns() + int(timeout*1e9)
        while (remaining := (deadline-perf_counter_ns())/1e9) > 0:
            sleep(min(.05, remaining))
            g.tick()
        g.mark_time("comparison_timeout")
        g.fault = None
    elif g.fault == "receipt":
        check(g.receipt_lost and pending(g.a, g.run), "no durable backlog")
        g.await_next()
        g.mark_time("discard_receipt_restart")
        g.receipt_lost = False
        g.fault = "permanent" if condition == "final_ack_missing" else None
        restart(g, "AGV")
        g.claim()

    deadline = perf_counter_ns() + int(final_wait*1e9)
    g.mark_time("observation_window", deadline_ns=deadline)
    while True:
        describe(g, row, timeout)
        if not row["unrecovered"]:
            break
        if perf_counter_ns() >= deadline:
            g.mark_time("observation_deadline")
            raise AssertionError("required synchronization boundary still unobserved")
        g.tick()
        sleep(.01)
    g.stopped(checkpoint)
    g.sample("recovered")


def upload(g, runs):
    check(g.pi.upload_one(g.cloud) is False, "offline upload should fail")
    g.run = None
    restored = g.mark_time("internet_restored")
    g.wall += 2
    g.cloud.failure = None
    uploads = {}
    while job := g.pi.next_upload():
        start = perf_counter_ns()
        check(g.pi.finish_upload(transfer(g.cloud, job)), job.item["item_id"])
        end = g.mark_time("firebase_double_saved", batch_run=job.run_id,
                          processing_ns=perf_counter_ns()-start)
        count = uploads.get(job.run_id, (0, None))[0]
        uploads[job.run_id] = count+1, end
    check(not g.pi.stats()["pending_count"], "remote backlog did not drain")
    for row in runs:
        count, last = uploads[row["run"]]
        check(count == row["final_seq"], uploads)
        row.update(firebase_double_ms=(last-restored)/1e6, firebase_double_count=count)
    g.sample("remote_drained")


def measure(root, *, timeout=8.5, final_wait=5.0, permanent=False):
    """Run three work cycles, preserving both JSON artifacts even on failed checks."""
    if timeout < 0 or final_wait <= 0:
        raise ValueError("invalid observation deadlines")
    root.mkdir()
    runs = []
    g = MeasuredRig(root)
    failure = None
    try:
        with g:
            g.start()
            g.claim()
            g.cloud.failure = "OFFLINE"
            last = "final_ack_missing" if permanent else "receipt_loss_restart"
            for condition in ("normal", "end_record_delay", last):
                g.run = None
                run = g.open()
                g.run = run
                row = dict(run=run, condition=condition, failure=None)
                runs.append(row)
                try:
                    exercise(g, row, timeout, final_wait)
                except BaseException as exc:
                    row["failure"] = str(exc) or type(exc).__name__
                    try:
                        describe(g, row, timeout)
                    except Exception as evidence_error:
                        row["snapshot_failure"] = str(evidence_error)
                    raise
            check(sum(e.type == "RUNNING" for e in g.records) == 3, "unexpected replay")
            upload(g, runs)
    except BaseException as exc:
        failure = str(exc) or type(exc).__name__
        raise
    finally:
        result = dict(runs=runs, failure=failure, clock=clock_info(), threshold_ms=timeout*1000,
                      final_wait_ms=final_wait*1000,
                      timeout_count=sum(r.get("timeout", True) for r in runs),
                      unrecovered_count=sum(r.get("unrecovered", True) for r in runs),
                      latency_ms={s: distribution(r.get("latency_ms", {}).get(s) for r in runs)
                                  for s in STAGES},
                      firebase_double_ms=distribution(r.get("firebase_double_ms") for r in runs),
                      processing_ms={s: distribution(e["processing_ns"]/1e6 for e in g.events
                                                      if e["name"] == s)
                                     for s in ("agv_record", "rpi_receive", "firebase_double_saved")},
                      duplicate_delivery_count=sum(n-1 for n in g.received.values()))
        write_json(root / "summary.json", result)
    return result


def recover_copy(source, target):
    """Deliver durable history on a copy. The repair path opens no command channel."""
    target.mkdir()
    for name in ("AGVStore", "RPiStore"):
        copytree(source / name, target / name)
    limits = Limits(2 << 20)
    with AGVStore(target / "AGVStore", limits=limits) as agv, RPiStore(
            target / "RPiStore", limits=limits) as pi:
        rows = []
        while batch := agv.next_batch():
            items = batch["items"]
            known = sum(pi.db.execute("SELECT 1 FROM items WHERE item_id=?",
                                      (item["item_id"],)).fetchone() is not None for item in items)
            before = pi.db.execute("SELECT count(*) FROM items").fetchone()[0]
            count = agv.apply_receipt(pi.receive(batch))
            after = pi.db.execute("SELECT count(*) FROM items").fetchone()[0]
            growth = after-before
            check(count == len(items) and growth == len(items)-known,
                  (batch["run_id"], count, before, after))
            rows.append(dict(run=batch["run_id"], confirmed=count, already_stored=known,
                             seq=[item["seq"] for item in items], duplicate_rows=0))
        check(not agv.stats()["pending_count"], "backlog remained")
    result = dict(batches=rows, pending=0, command_channel_opened=False)
    write_json(target / "recovery.json", result)
    return result
