"""Real 9B camera and mode selection only. Never start auto or send directional input."""
import argparse
import json
import os
from pathlib import Path
from sqlite3 import OperationalError

from PySide6.QtWidgets import QApplication

from .operator_view import View, ms, pause
from .watch import boundary, reader


def require(value, message):
    if not value:
        raise RuntimeError(message)


def measure(view, db, boot, rows, count):
    w = view.w
    view.wait(lambda: view.zero and view.storage.get("can_open") and view.c.frame
              and len(view.frames) >= 3 and w.state_name == "STANDBY"
              and w.ui.startBtn.isEnabled(), "idle", 12)
    require(view.state["boot_id"] == boot, "unexpected AGV boot")
    require(not view.state.get("session_id") and not view.state.get("run_id"), "already in use")
    require(not view.outputs, "unexpected nonzero PWM")
    w.ui.startBtn.click()
    view.wait(lambda: view.data.get("enabled") and view.data.get("owner"), "ownership")
    session = view.state["session_id"]
    ends = {}

    def sample():
        # Continue observing earlier uploads while the next run is in progress.
        for key, ended in ends.items():
            row = rows[key]
            if "cloud_confirmed_ms" in row:
                continue
            try:
                status = boundary(db, key)
            except OperationalError:
                continue
            if status and status["saved"]:
                require(status["outcome"] == "RUN_ENDED", "unexpected boundary")
                row.setdefault("rpi_saved_ms", ms() - ended)
                row["final_seq"] = status["final"]
                if status["confirmed"]:
                    row["cloud_confirmed_ms"] = ms() - ended

    view.on_poll = sample

    def stable():
        return (view.zero and view.state.get("boot_id") == boot and view.data.get("owner")
                and view.state.get("session_id") == session and view.data.get("enabled")
                and not view.data.get("pending") and not view.outputs)

    for _ in range(count):
        view.wait(lambda: stable() and w.state_name == "STANDBY" and not view.state.get("run_id")
                  and view.storage.get("can_open") and w.run.isEnabled(), "idle between runs")
        frame_count = len(view.frames)
        opened = ms()
        w.run.click()
        view.wait(lambda: stable() and view.storage.get("opened") and view.state.get("run_id")
                  and len(view.frames) > frame_count, "opening")
        key = view.state["run_id"]
        require(key not in rows and view.state["environment_id"] == "mat", "run identity")
        row = rows[key] = dict(open_ms=ms() - opened)

        def select(button, target):
            view.wait(lambda: stable() and view.state.get("run_id") == key and button.isEnabled(),
                      "before " + target)
            started = ms()
            button.click()
            view.wait(lambda: stable() and view.state.get("run_id") == key and w.state_name == target,
                      target, 3)
            row[target.lower() + "_ms"] = ms() - started

        select(w.auto, "AUTO_READY")
        select(w.manual, "MANUAL_READY")
        require(w.run.isEnabled() and stable(), "end unavailable")
        end = ends[key] = ms()
        w.run.click()

        def record():
            if view.zero and w.state_name == "STANDBY" and not view.state.get("run_id"):
                if view.storage.get("can_open") and stable():
                    row.setdefault("next_allowed_ms", ms() - end)
                    if w.run.isEnabled():
                        row.setdefault("next_button_ms", ms() - end)
            return "next_button_ms" in row and "rpi_saved_ms" in row

        view.wait(record, "end and next admission", 9)
        row["frames"] = len(view.frames) - frame_count

    view.wait(lambda: stable() and w.ui.startBtn.isEnabled(), "before release")
    w.ui.startBtn.click()
    view.wait(lambda: view.zero and not view.state.get("session_id") and not view.state.get("run_id"),
              "release", 5)
    view.wait(lambda: all("cloud_confirmed_ms" in row for row in rows.values()),
              "cloud confirmation still pending", 25)
    view.on_poll = None
    require(not view.outputs and not set(view.states).intersection(
        {"AUTO_ACQUIRE", "AUTO_ACTIVE", "MANUAL_ACTIVE", "AUTO_LOCAL"}), "unexpected motion state")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checked-motor-double-boot", required=True)
    parser.add_argument("--count", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    app = QApplication([])
    db = reader(Path("state/rpi"))
    with args.out.open("x", encoding="utf8") as file:
        view = View(8074)
        result = dict(scope="9B mode selection only, no driving", runs={}, passed=False)
        try:
            measure(view, db, args.checked_motor_double_boot, result["runs"], args.count)
            result["passed"] = True
        except RuntimeError as exc:
            result["error"] = str(exc)
            if view.data.get("owner"):
                view.c.stop()
                pause(800)
        finally:
            result.update(states=view.states, samples=view.count, frames=len(view.frames),
                          offline_samples=view.offline, nonzero=sorted(view.outputs),
                          zero=bool(view.zero), open_run=view.state.get("run_id"))
            json.dump(result, file, indent=2)
            db.close()
            view.close()
            app.processEvents()
        print(result)
        return int(not result["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
