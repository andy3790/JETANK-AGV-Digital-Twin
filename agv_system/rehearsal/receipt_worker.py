"""One-shot RPi double that exits after durable receive, before delivering receipt."""

import json
import os
from pathlib import Path
import sys
from time import perf_counter_ns

from agv_system.storage import Limits, RPiStore


EXIT_AFTER_COMMIT = 75


def main():
    root = Path(sys.argv[1])
    batch = json.load(sys.stdin)
    store = RPiStore(root, limits=Limits(2 << 20), clock=lambda: float(sys.argv[2]))
    start = perf_counter_ns()
    result = store.receive(batch)
    end = perf_counter_ns()
    # Diagnostic pipe only. The transport never sees an acknowledgment from this process.
    print(json.dumps(dict(ns=end, processing_ns=end-start,
                          persisted_ids=result["stored_ids"])), flush=True)
    os._exit(EXIT_AFTER_COMMIT)


if __name__ == "__main__":
    main()
