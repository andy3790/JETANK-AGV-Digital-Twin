"""Three local Qt + MQTT runs, independent cloud and AGV faults, no live clients."""
import argparse
import json
import os
from pathlib import Path
from sqlite3 import OperationalError
from tempfile import TemporaryDirectory
from threading import Event

from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from agv_system.console import Console
from agv_system.console.http import LocalHTTP
from agv_system.console.runtime import HistoryWorker, mqtt_loop, start_worker
from agv_system.storage import item_id
from agv_system.storage.sync import CloudSync
from .bench import Cloud, Edge, broker
from .operator_view import View, ms
from .watch import boundary, disk, reader, rss


def require(condition, msg):
    if not condition:
        raise RuntimeError(msg)


def cycle(view, edge, cloud, report, roots):
    w, c = view.w, view.c
    view.wait(lambda: w.reported and view.storage.get("can_open"), "local startup", 10)
    stores = {name: reader(folder) for name, folder in roots.items()}
    ends = {}
    rows = report["runs"]

    def sample():
        for key, start in ends.items():
            row = rows[key]
            for name, db in stores.items():
                metric = "cloud_ms" if name == "pi" else "agv_receipt_ms"
                if metric in row:
                    continue
                try:
                    st = boundary(db, key)
                except OperationalError:
                    continue
                if not st or not st["saved"]:
                    continue
                row.setdefault(name + "_saved_ms", ms() - start)
                if st["confirmed"]:
                    row.setdefault(metric, ms() - start)
            if (view.zero and not view.state.get("run_id") and view.storage.get("can_open")
                    and w.run.isEnabled()):
                row.setdefault("next_allowed_ms", ms() - start)

    def resources():
        report["resources"].append(dict(rss_kib=rss(os.getpid()),
                                        **{name + "_bytes": disk(folder)
                                           for name, folder in roots.items()}))

    def claim():
        view.tap(w.ui.startBtn, "claim")
        view.wait(lambda: view.data.get("enabled"), "echo")

    view.on_poll = sample
    try:
        resources()
        claim()
        for turn in range(3):
            view.outputs.clear()
            t = view.tap(w.run, "open")
            view.wait(lambda: view.storage.get("opened") and view.state.get("run_id"), "opened")
            key = view.state["run_id"]
            require(key not in rows and view.state.get("environment_id") == "mat", "run scope")
            row = rows[key] = {"open_ms": ms() - t}
            if turn == 1:
                require(cloud.failures and view.storage["rpi"]["pending_count"] > 0,
                        "second run must open while the cloud is unavailable")
                report["backlog_on_reopen"] = view.storage["rpi"]["pending_count"]
                cloud.failure = None
            view.tap(w.auto, "auto mode")
            view.wait(lambda: w.state_name == "AUTO_READY", "automatic ready")
            t = view.tap(w.action, "start line following")
            row["auto_pwm_ms"] = view.wait(lambda: "AUTO_ACTIVE" in view.outputs, "auto PWM") - t
            if turn == 2:
                view.wait(lambda: cloud.recovered, "lookup after lost reply", 10)
                require(w.state_name == "AUTO_ACTIVE" and any(edge.motor.pwm), "inactive before cut")
                t = ms()
                edge.cut.set()
                row["loss_stop_ms"] = view.wait(
                    lambda: "LINK_LOST" in edge.transitions and edge.motor.pwm == (0., 0.)
                    and not view.data.get("current"), "link loss and zero") - t
                before = edge.nonzero
                view.delay(600)
                edge.cut.clear()
                view.wait(lambda: edge.restored.is_set() and view.zero and w.state_name == "LINK_LOST",
                          "reconnected, still stopped")
                view.delay(650)
                require(edge.nonzero == before and not view.state.get("session_id")
                        and view.zero and not c.held and view.state.get("run_id") == key,
                        "automatic restart after link loss")
                report["restart_outputs"] = edge.nonzero - before
                claim()
                view.tap(w.action, "explicit reset")
                view.wait(lambda: w.state_name == "STANDBY" and view.zero, "reset complete")
            else:
                view.tap(w.ui.midBtn, "stop")
                view.wait(lambda: view.zero and w.state_name == "STANDBY", "auto stop")
            view.tap(w.manual, "manual mode")
            view.wait(lambda: w.state_name == "MANUAL_READY", "manual ready")
            view.tap(w.action, "neutral")
            view.wait(w.ui.goBtn.isEnabled, "armed")
            view.delay(450)
            view.wait(w.ui.goBtn.isEnabled, "sustained neutral")
            t = ms()
            QTest.mousePress(w.ui.goBtn, Qt.LeftButton)
            row["manual_pwm_ms"] = view.wait(lambda: "MANUAL_ACTIVE" in view.outputs,
                                             "manual PWM") - t
            view.delay(400)
            require(w.state_name == "MANUAL_ACTIVE" and c.held and any(edge.motor.pwm),
                    "manual hold interrupted")
            t = ms()
            QTest.mouseRelease(w.ui.goBtn, Qt.LeftButton)
            row["release_ms"] = view.wait(lambda: view.zero and edge.motor.pwm == (0., 0.)
                                           and not c.held, "manual zero") - t
            require(edge.stops[-1:] == ["BUTTON_RELEASED"], "manual release not confirmed")
            view.tap(w.ui.midBtn, "stop before end")
            view.wait(lambda: view.zero and w.state_name == "STANDBY", "stop confirmed")
            ends[key] = view.tap(w.run, "end")
            view.wait(lambda: "next_allowed_ms" in row and "pi_saved_ms" in row, "next run")
            if turn == 0:
                require("cloud_ms" not in row and cloud.failure == "OFFLINE", "premature confirmation")
            resources()
        view.wait(lambda: all("agv_receipt_ms" in r and "cloud_ms" in r for r in rows.values())
                  and view.storage["rpi"]["pending_count"] == 0
                  and view.storage["agv"]["pending_count"] == 0, "final sync", 18)
        for key, row in rows.items():
            states = [boundary(db, key) for db in stores.values()]
            require(states[0] == states[1] and states[0]["confirmed"]
                    and states[0]["outcome"] == "RUN_ENDED", "receipt mismatch")
            count = states[0]["final"]
            actual = {k for k, job in cloud.documents.items() if job.run_id == key}
            require(actual == {item_id("AGV_01", key, n) for n in range(1, count + 1)},
                    "missing or extra cloud sequence")
            row["final_seq"] = count
        require(cloud.recovered and cloud.put_count == len(cloud.documents), "duplicate create")
        require(len(edge.connections) == len(set(edge.connections)) == 2, "connection generation")
        view.tap(w.ui.startBtn, "release")
        view.wait(lambda: view.zero and not view.state.get("session_id"), "released")
        view.delay(800)  # let both storage workers publish post-release statistics
        view.wait(lambda: view.storage["agv_current"] and view.storage["rpi_current"] and
                  view.storage["agv"]["pending_count"] == view.storage["rpi"]["pending_count"] == 0,
                  "all confirmed")
        resources()
        report.update(lost_reply_recovered=cloud.recovered, puts=cloud.put_count,
                      agv_pending=view.storage["agv"]["pending_count"],
                      pi_pending=view.storage["rpi"]["pending_count"],
                      distinct=len(cloud.documents), offline_attempts=cloud.failures,
                      connections=len(edge.connections), displayed_frames=len(view.frames))
    finally:
        view.on_poll = None
        for db in stores.values():
            db.close()


def run(report, root, port, ready_only):
    roots = {"agv": root / "agv", "pi": root / "pi"}
    done = Event()
    console = Console(max_pwm=.25)
    cloud = Cloud()
    if ready_only:
        cloud.failure = None
    sync = CloudSync(lambda: cloud)
    history = HistoryWorker(console, roots["pi"], done, create=True, sync=sync)
    edge = Edge(console, port)
    with LocalHTTP(console, 0) as http:
        workers = [start_worker(http.serve_forever), start_worker(history.run),
                   start_worker(sync.run, done),
                   start_worker(mqtt_loop, console, history, done, host="127.0.0.1", port=port),
                   start_worker(edge.run, roots["agv"], done)]
        view = View(http.server_port)
        try:
            if ready_only:
                from .stationary import measure
                view.wait(lambda: view.storage.get("can_open"), "local startup", 10)
                db = reader(roots["pi"])
                try:
                    measure(view, db, edge.boot, report["runs"], 3)
                    require(edge.nonzero == 0, "nonzero during readiness check")
                    report["displayed_frames"] = len(view.frames)
                finally:
                    db.close()
            else:
                cycle(view, edge, cloud, report, roots)
        finally:
            view.close()
            done.set()
            http.shutdown()
            for worker in workers:
                worker.join(5)
            report.update(edge_error=edge.error, edge_states=edge.transitions, ui_states=view.states,
                          storage_error=edge.storage_error, storage_alive=edge.storage_alive,
                          stops=edge.stops, rejections=edge.rejections,
                          manual_age_ms=edge.manual_age_ms,
                          drops=dict(edge.endpoint.drops) if edge.endpoint else {},
                          nonzero_samples=edge.by_mode, offline_samples=view.offline,
                          steps=edge.steps, step_max_ms=round(edge.step_max_ms, 2),
                          workers_alive=sum(worker.is_alive() for worker in workers))
        require(not edge.error and not edge.storage_error and not edge.storage_alive
                and not report["workers_alive"], "storage or worker shutdown")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--ready-only", action="store_true",
                   help="Exercise the stationary check against the isolated stack.")
    args = p.parse_args()
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    app = QApplication([])
    report = dict(scope="RPi loopback MQTT, synthetic frames, MotorDouble, LocalFirebase",
                  ready_only=args.ready_only, runs={}, resources=[], passed=False)
    with args.out.open("x", encoding="utf8") as file:
        try:
            with TemporaryDirectory(prefix="phase10-") as folder, broker(Path(folder)) as port:
                run(report, Path(folder), port, args.ready_only)
            report["passed"] = True
        except Exception as exc:
            report["error"] = repr(exc)
            raise
        finally:
            json.dump(report, file, indent=2)
            app.processEvents()
    print("PASS", len(report["runs"]), "runs", report["displayed_frames"], "displayed frames")


if __name__ == "__main__":
    main()
