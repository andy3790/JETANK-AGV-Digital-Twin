"""Run a loopback-only synthetic dispatch with both 4A stores."""

import argparse
from pathlib import Path
from threading import Event
from time import sleep

from agv_system.console.demo import DemoStorage, drain, exchange_history
from agv_system.console.http import ASSETS, LocalHTTP
from agv_system.console.runtime import HistoryWorker, start_worker
from agv_system.transport import new_id

from .panel import Panel
from .simulation import Simulation


def server(panel, port):
    http = LocalHTTP(panel, port)
    http.assets = {path: ((Path(__file__).parent / filename).read_bytes(), media)
                   for path, (filename, media) in ASSETS.items()}
    return http


def exchange(sim, history, storage):
    """4B demo receipt flow. SQLite stays on its worker threads."""
    for record in drain(sim.records):
        storage.records.put(record)
    exchange_history(sim.edge, history, storage, sim.panel.receive, sim.panel.link_online)


def run(root, port, exit_requested):
    panel, shutdown, boot = Panel(), Event(), new_id()
    storage = DemoStorage(root / "agv", boot, shutdown)
    rpi = root / "rpi"
    history = HistoryWorker(panel, rpi, shutdown, create=not rpi.exists())
    with server(panel, port) as http:
        workers = [start_worker(storage.run), start_worker(history.run)]
        sim = None
        try:
            report = storage.boot.get(timeout=5)
            sim = Simulation(panel, boot, locked=report.locked, checks_ok=report.checks_ok,
                             interrupted_run_id=report.interrupted_run_id)
            workers.append(start_worker(http.serve_forever, .1))
            print(http.url, flush=True)
            queued_lock = None
            while not exit_requested.is_set():
                result = sim.pump(*drain(storage.replies), stats=storage.stats)
                if result.lock_write and result.lock_write.request_id != queued_lock:
                    queued_lock = result.lock_write.request_id
                    storage.locks.put(result.lock_write)
                status = result.status
                if status.run_id:
                    storage.recent_run = status.run_id
                exchange(sim, history, storage)
                exit_requested.wait(.012)
        except KeyboardInterrupt:
            pass
        finally:
            try:
                if sim:
                    panel.close_screens()
                    sim.close()
                    exchange(sim, history, storage)
                    sleep(.1)
                if len(workers) == 3:
                    http.shutdown()
            finally:
                shutdown.set()
                for worker in workers:
                    worker.join(3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", required=True)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8077)
    args = parser.parse_args()
    run(args.store, args.port, Event())
