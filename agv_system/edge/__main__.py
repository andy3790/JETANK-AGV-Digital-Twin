"""Local JSON-lines operator for the motor double, or a finite synthetic demo."""

import argparse
from base64 import b64decode
from dataclasses import asdict
import json
from queue import Empty, Full, Queue
import sys
from threading import Event, Thread
from time import monotonic
from uuid import uuid4

import numpy as np

from agv_system.control import Connected, Fault, Message
from . import DriveService, Frame, FrameFeed, MotorDouble, RejoinModel, monotonic_ms
from .demo import main as demo
from .motor import local_stop


class _PipeInput:
    """One stdin reader, one control owner. Only the reader can wait for space."""

    def __init__(self, frames, shutdown):
        self.frames = frames
        self.shutdown = shutdown
        self._ordinary = Queue(128)
        self._priority = Queue(32)
        # A full stop queue must not delay the first bad-line fault. Only
        # the reader sets this latch and only the control owner reports it.
        self._bad_line = Event()
        self._reported = False

    def _decode(self, line):
        item = json.loads(line)
        if not isinstance(item, dict):
            raise ValueError("expected a JSON object")
        if self._bad_line.is_set() and item.get("topic") != "cmd/stop":
            return None
        if "bgr" in item:
            raw = b64decode(item.pop("bgr"), validate=True)
            pixels = np.frombuffer(raw, np.uint8).reshape(224, 224, 3)
            return Frame(bgr=pixels, **item)
        return Message(**item)

    def read(self, lines):
        overloaded = False
        try:
            for line in lines:
                try:
                    event = self._decode(line)
                except (ValueError, TypeError, OverflowError, RecursionError):
                    if not self._bad_line.is_set():
                        self._bad_line.set()
                    continue
                if event is None:
                    continue
                if isinstance(event, Frame):
                    self.frames.offer(event)
                elif event.topic == "cmd/stop":
                    self._priority.put(event)
                elif not overloaded:
                    try:
                        self._ordinary.put_nowait(event)
                    except Full:
                        # Fail closed, but keep reading operator stops until EOF.
                        overloaded = True
                        self._priority.put(Fault("LOCAL_INPUT_OVERFLOW"))
        except Exception:
            # Unlike a malformed line, a failed stream cannot be resumed.
            self._priority.put(Fault("LOCAL_STREAM_ERROR"))
        else:
            # Both terminal markers follow every previously received stop.
            self._priority.put(None)

    @staticmethod
    def _drain(inbox):
        for _ in range(inbox.maxsize):
            try:
                yield inbox.get_nowait()
            except Empty:
                break

    def receive(self):
        # Snapshot ordinary traffic first so a later echo cannot race ahead
        # of a stop. Deliver the priority lane first in the same 2A batch.
        ordinary = list(self._drain(self._ordinary))
        batch = []
        for event in self._drain(self._priority):
            if event is None:
                batch.append(local_stop("EOF"))
                self.shutdown.set()
                break
            batch.append(event)
            if isinstance(event, Fault) and event.reason == "LOCAL_STREAM_ERROR":
                self.shutdown.set()
                break
        if not self._reported and self._bad_line.is_set():
            batch.append(Fault("LOCAL_INPUT_ERROR"))
            self._reported = True
        return batch + ordinary


def serve(runtime):
    """Trusted local pipe only. Never synthesizes a claim, echo, or start."""
    model = RejoinModel(runtime)
    boot = uuid4().hex
    frames = FrameFeed()
    records = Queue(512)
    shutdown = Event()
    inbox = _PipeInput(frames, shutdown)

    def write():
        try:
            while (c := records.get()) is not None:
                r = c.result
                if r.tick or r.acks or r.records or r.drops or c.view or c.steering or c.outputs:
                    print(json.dumps(asdict(c), allow_nan=False), flush=True)
        finally:
            shutdown.set()

    writer = Thread(target=write, daemon=True)
    writer.start()
    try:
        with DriveService(boot, frames=frames, clock=monotonic_ms, motor=MotorDouble(),
                          policy_factory=lambda: model.new_policy(seconds=monotonic),
                          records=records, mock_max_pwm=.4) as service:
            service.start(locked=False, checks_ok=True)
            service.step(Connected(uuid4().hex))
            # Decode JSON per line so a bad byte cannot discard later lines
            # in the text decoder's read-ahead buffer.
            stream = getattr(sys.stdin, "buffer", sys.stdin)
            Thread(target=inbox.read, args=(stream,), daemon=True).start()
            service.run(inbox.receive, shutdown)
    finally:
        if not records.full():
            records.put_nowait(None)
        writer.join(timeout=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serve", metavar="RUNTIME", help="v12 runtime folder for local stdin/stdout")
    args = parser.parse_args()
    if args.serve:
        serve(args.serve)
    else:
        demo()

if __name__ == "__main__":
    main()
