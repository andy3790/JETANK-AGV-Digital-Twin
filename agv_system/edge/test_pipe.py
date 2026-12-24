"""In-memory pipe tests, plus an explicit CLI check with the v12 runtime."""

from base64 import b64encode
from dataclasses import asdict, replace
from itertools import product
import json
from queue import Queue
import subprocess
import sys
from threading import Event, Thread

from agv_system.control import Fault, Message, State
from agv_system.edge.__main__ import _PipeInput
from agv_system.edge.motor import ZERO
from agv_system.edge.test_stops import StopScenarios, stop


def line(message):
    return json.dumps(asdict(message)) + "\n"


SHORT_FRAME = '{"boot_id":"boot","frame_id":6,"capture_ms":152,"bgr":"AA=="}\n'
DAMAGED = {"JSON": '{"bgr":\n', "base64": SHORT_FRAME.replace("AA==", "@@@@"),
           "length": SHORT_FRAME}
STOP_BATCHES = (("STOP",), ("LOCK_STOP",), ("STOP", "LOCK_STOP", "LOCK_STOP", "STOP"))


class PipeTests(StopScenarios):
    def test_healthy_frame_and_press_before_operator_stop(self):
        s = self.armed()
        shutdown = Event()
        pipe = _PipeInput(s.frames, shutdown)
        frame = json.dumps(dict(boot_id=s.boot, frame_id=3, capture_ms=152,
                                bgr=b64encode(bytes(224 * 224 * 3)).decode("ascii"))) + "\n"
        received = []

        def lines():
            yield frame
            yield line(s.manual(2, 3, 1., 0., True))
            received.extend(pipe.receive())
            yield line(stop("LOCK_STOP"))

        pipe.read(lines())
        press = s.step(152, *received)
        self.assertEqual(press.view.frame_id, 3)
        self.assertEqual(press.result.status.state, State.MANUAL_ACTIVE)
        self.assertEqual([w.pwm for w in press.outputs], [(.13, .13)])
        s.now = 153
        s.service.run(pipe.receive, shutdown)
        self.assertEqual(s.status.state, State.STOP_LOCKED)
        self.assertTrue(s.service.result.lock_write.locked)
        self.assertEqual(s.motor.pwm, ZERO)

    def test_bad_line_and_operator_stops_in_one_batch(self):
        for count, kind, first, ops in product((0, 129), DAMAGED, (True, False), STOP_BATCHES):
            with self.subTest(count=count, kind=kind, first=first, ops=ops):
                s = self.moving()
                epoch = s.status.drive_epoch
                shutdown = Event()
                pipe = _PipeInput(s.frames, shutdown)
                stops = [line(stop(op)) for op in ops]
                tail = [DAMAGED[kind]] + stops if first else stops + [DAMAGED[kind]]
                pipe.read([line(s.echo())] * count + tail)
                s.now = 152
                s.service.run(pipe.receive, shutdown)
                cycles = [c for c in s.history() if c.ms >= 152]
                self.assertEqual([(w.reason, w.pwm) for c in cycles for w in c.outputs],
                                 [("stop", ZERO), ("exit", ZERO)])
                self.assertTrue(all(c.result.permit is None for c in cycles))
                self.assertEqual(s.status.drive_epoch, epoch + 1)
                self.assertEqual((s.status.state, s.status.motor_output), (State.FAULT, "ZERO_CONFIRMED"))
                reasons = [r.reason for c in cycles for r in c.result.records if r.type == "INHIBIT"]
                self.assertEqual(reasons.count("LOCAL_INPUT_ERROR"), 1)
                self.assertEqual(reasons.count("LOCAL_INPUT_OVERFLOW"), int(count > 128))
                acks = [(a.command_id, a.result) for c in cycles for a in c.result.acks
                        if a.command_id in ops]
                expected = [(op, "ACCEPTED") for op in ops]
                if "LOCK_STOP" in ops:
                    self.assertEqual(set(s.status.inhibits), {"FAULT", "STOP_LOCKED"})
                    self.assertTrue(s.service.result.lock_write.locked)
                    self.assertEqual({c.result.lock_write for c in cycles}, {s.service.result.lock_write})
                else:
                    self.assertIsNone(s.service.result.lock_write)
                    expected.append(("STOP", "APPLIED"))
                self.assertEqual(acks, expected)

    def test_open_pipe_fault_blocks_motion_and_later_lock_survives(self):
        s = self.moving()
        shutdown, consumed = Event(), Event()
        pipe = _PipeInput(s.frames, shutdown)
        chunks = Queue(1)

        def lines():
            while (chunk := chunks.get()) is not None:
                yield from chunk
                consumed.set()

        def send(chunk):
            consumed.clear()
            chunks.put_nowait(chunk)
            self.assertTrue(consumed.wait(3))
            events = pipe.receive()
            self.assertFalse(shutdown.is_set())
            return events

        reader = Thread(target=pipe.read, args=(lines(),), daemon=True)
        reader.start()
        try:
            fault = s.step(152, *send([SHORT_FRAME]))
            self.assertEqual(fault.result.status.state, State.STOPPING)
            self.assertIn("FAULT", s.status.inhibits)
            self.assertEqual([(w.ms, w.pwm) for w in fault.outputs], [(152, ZERO)])
            self.assertEqual(s.step(153).result.status.motor_output, "ZERO_CONFIRMED")
            self.assertEqual(s.status.state, State.FAULT)
            reset = Message("cmd/control", dict(**s.link(), command_id="reset", op="RESET",
                                               expected_rev=s.status.state_rev))
            self.assertFalse(send([line(reset), line(s.echo()), line(s.manual(3, 2, 1., 0., True))]))
            self.assertEqual(s.step(154).result.status.state, State.FAULT)
            lock = line(stop("LOCK_STOP"))
            locked = s.step(155, *send([lock, lock]))
            self.assertEqual([(a.command_id, a.result) for a in locked.result.acks],
                             [("LOCK_STOP", "ACCEPTED")] * 2)
            self.assertEqual([w.pwm for w in locked.outputs], [ZERO])
            self.assertEqual(s.step(156).result.status.motor_output, "ZERO_CONFIRMED")
            self.assertEqual(set(s.status.inhibits), {"FAULT", "STOP_LOCKED"})
            self.assertTrue(locked.result.lock_write.locked)
        finally:
            chunks.put_nowait(None)
            reader.join(timeout=3)
        self.assertFalse(reader.is_alive())
        s.service.run(pipe.receive, shutdown)
        self.assertEqual(s.service.result.lock_write, locked.result.lock_write)
        cycles = [c for c in s.history() if c.ms >= 152]
        self.assertTrue(all(c.result.permit is None for c in cycles))
        self.assertTrue(all(w.pwm == ZERO for c in cycles for w in c.outputs))
        self.assertFalse(any(a.command_id == "LOCK_STOP" and a.result != "ACCEPTED"
                             for c in cycles for a in c.result.acks))

    def test_bad_line_burst_with_full_stop_queue(self):
        s = self.moving()
        full, shutdown = Event(), Event()
        pipe = _PipeInput(s.frames, shutdown)
        self.assertEqual((pipe._ordinary.maxsize, pipe._priority.maxsize), (128, 32))

        def lines():
            # Retained stops fill the queue without granting a valid stop.
            yield from [line(replace(stop(), retained=True))] * 32
            for _ in range(256):
                yield from DAMAGED.values()
            full.set()
            yield line(stop("LOCK_STOP"))

        reader = Thread(target=pipe.read, args=(lines(),), daemon=True)
        reader.start()
        self.assertTrue(full.wait(3))
        first = s.step(152, *pipe.receive())
        self.assertFalse(shutdown.is_set())
        self.assertEqual(first.result.drops.count("RETAINED"), 32)
        self.assertEqual([w.pwm for w in first.outputs], [ZERO])
        self.assertIn("FAULT", s.status.inhibits)
        reader.join(timeout=3)
        self.assertFalse(reader.is_alive())
        s.service.run(pipe.receive, shutdown)
        cycles = [c for c in s.history() if c.ms >= 152]
        self.assertEqual(sum(r.type == "INHIBIT" and r.reason == "LOCAL_INPUT_ERROR"
                             for c in cycles for r in c.result.records), 1)
        self.assertEqual(set(s.status.inhibits), {"FAULT", "STOP_LOCKED"})
        self.assertEqual(s.status.motor_output, "ZERO_CONFIRMED")
        self.assertTrue(s.service.result.lock_write.locked)
        self.assertTrue(all(c.result.permit is None for c in cycles))
        self.assertTrue(all(w.pwm == ZERO for c in cycles for w in c.outputs))

    def test_stream_failure_is_terminal_and_preserves_prior_lock(self):
        s = self.moving()
        shutdown = Event()
        pipe = _PipeInput(s.frames, shutdown)

        def broken_stream():
            yield line(stop("LOCK_STOP"))
            raise OSError("pipe closed unexpectedly")

        pipe.read(broken_stream())
        events = pipe.receive()
        self.assertTrue(shutdown.is_set())
        self.assertIn(Fault("LOCAL_STREAM_ERROR"), events)
        c = s.step(152, *events)
        self.assertIsNone(c.result.permit)
        self.assertEqual([w.pwm for w in c.outputs], [ZERO])
        self.assertTrue(c.result.lock_write.locked)
        self.assertEqual(set(s.status.inhibits), {"FAULT", "STOP_LOCKED"})
        self.assertEqual(s.step(153).result.status.motor_output, "ZERO_CONFIRMED")

    def test_saturated_stop_and_eof(self):
        for count in (127, 128, 129):
            for ops in STOP_BATCHES:
                for split in (False, True):
                    with self.subTest(count=count, ops=ops, split=split):
                        s = self.moving()
                        epoch = s.status.drive_epoch
                        shutdown = Event()
                        pipe = _PipeInput(s.frames, shutdown)
                        s.now = 152
                        received = []

                        def lines():
                            yield from [line(s.echo())] * count
                            for op in ops:
                                yield line(stop(op))
                            if split:  # Drain while the input is still open.
                                batch = pipe.receive()
                                received.extend(batch)

                        # No consumer can race the prefill, even on a fast PC.
                        pipe.read(lines())
                        if split:
                            self.assertFalse(shutdown.is_set())
                            topics = [e.topic for e in received if hasattr(e, "topic")]
                            self.assertEqual(topics, ["cmd/stop"] * len(ops) +
                                             ["link/echo"] * min(count, 128))
                            s.step(152, *received)
                            self.assertEqual(s.motor.pwm, ZERO)
                        s.service.run(pipe.receive, shutdown)
                        cycles = [c for c in s.history() if c.ms >= 152]
                        self.assertEqual([(w.reason, w.pwm) for c in cycles for w in c.outputs],
                                         [("stop", ZERO), ("exit", ZERO)])
                        self.assertTrue(all(c.result.permit is None for c in cycles))
                        self.assertEqual((s.status.session_id, s.status.run_id, s.status.mission_id),
                                         ("S", "R", None))
                        self.assertEqual(s.status.drive_epoch, epoch + 1)
                        self.assertEqual(s.status.motor_output, "ZERO_CONFIRMED")
                        acks = [a for c in cycles for a in c.result.acks if a.command_id in ops]
                        self.assertEqual([a.command_id for a in acks if a.result == "ACCEPTED"], list(ops))
                        writes = {c.result.lock_write for c in cycles if c.result.lock_write}
                        if "LOCK_STOP" in ops:
                            self.assertIn("STOP_LOCKED", s.status.inhibits)
                            self.assertTrue(s.service.result.lock_write.locked)
                            self.assertEqual(writes, {s.service.result.lock_write})
                            self.assertEqual(len(acks), len(ops))  # No fake storage ACK.
                        else:
                            self.assertFalse(writes)
                            self.assertEqual(acks[-1].result, "APPLIED")
                        reasons = {r.reason for c in cycles for r in c.result.records}
                        self.assertEqual("LOCAL_INPUT_OVERFLOW" in reasons, count > 128)
                        self.assertNotIn("LOCAL_INPUT_ERROR", reasons)
                        expected = State.STOP_LOCKED if "LOCK_STOP" in ops else State.STANDBY
                        self.assertEqual(s.status.state, State.FAULT if count > 128 else expected)

    def test_stop_burst_backpressures_only_the_reader(self):
        s = self.moving()
        full, shutdown = Event(), Event()
        pipe = _PipeInput(s.frames, shutdown)
        size = pipe._priority.maxsize

        def lines():
            yield from [line(s.echo())] * 128
            yield from [line(stop())] * size
            full.set()
            yield line(stop("LOCK_STOP"))

        reader = Thread(target=pipe.read, args=(lines(),), daemon=True)
        reader.start()
        self.assertTrue(full.wait(3))
        first = s.step(152, *pipe.receive())
        self.assertFalse(shutdown.is_set())
        self.assertEqual([w.pwm for w in first.outputs], [ZERO])
        self.assertEqual([a.result for a in first.result.acks], ["ACCEPTED"] * size)
        reader.join(timeout=3)
        self.assertFalse(reader.is_alive())
        s.service.run(pipe.receive, shutdown)
        self.assertTrue(s.service.result.lock_write.locked)
        self.assertEqual((s.status.state, s.status.motor_output), (State.STOP_LOCKED, "ZERO_CONFIRMED"))
        cycles = [c for c in s.history() if c.ms >= 152]
        self.assertTrue(any(a.command_id == "LOCK_STOP" and a.result == "ACCEPTED"
                            for c in cycles for a in c.result.acks))
        self.assertTrue(all(w.pwm == ZERO for c in cycles for w in c.outputs))


def check_serve(runtime):
    """Run a separate model-backed service over OS pipes. Never opens a device."""
    command = [sys.executable, "-B", "-X", "utf8"]
    if sys.flags.no_site:
        command.append("-S")
    command.extend(["-m", "agv_system.edge", "--serve", runtime])
    echo = json.dumps(dict(topic="link/echo", payload=dict(
        boot_id="B", connection_id="C", session_id="S", tick_id=1))) + "\n"
    cases = [(n, "clean", b"") for n in (127, 128, 129, 4096)]
    cases.extend([(0, "length", SHORT_FRAME.encode()), (129, "length", SHORT_FRAME.encode()),
                  (0, "invalid-utf8", b'{"bgr":"\xff"}\n'),
                  (129, "burst", ("".join(DAMAGED.values()) * 256).encode())])
    for count, kind, damage in cases:
        ops = ("STOP", "LOCK_STOP", "LOCK_STOP", "STOP")
        stream = echo.encode() * count + damage + "".join(line(stop(op)) for op in ops).encode()
        child = subprocess.run(command, input=stream, capture_output=True, timeout=45, check=True)
        rows = [json.loads(row) for row in child.stdout.splitlines()]
        results = [row["result"] for row in rows]
        final = results[-1]
        acks = [(a["command_id"], a["result"]) for r in results for a in r["acks"]
                if a["command_id"] in ops]
        writes = [(w["reason"], w["pwm"]) for row in rows for w in row["outputs"]]
        locks = {r["lock_write"]["request_id"] for r in results if r["lock_write"]}
        errors = sum(rec["type"] == "INHIBIT" and rec["reason"] == "LOCAL_INPUT_ERROR"
                     for result in results for rec in result["records"])
        # The real reader and consumer may run between any two input lines.
        # Only deterministic prefill above requires a specific overflow count.
        if (acks.count(("LOCK_STOP", "ACCEPTED")) != 2 or ("STOP", "ACCEPTED") not in acks
                or not 4 <= len(acks) <= 5
                or any(result != "ACCEPTED" and (op, result) != ("STOP", "APPLIED")
                       for op, result in acks)
                or len(locks) != 1 or not (final["lock_write"] or {}).get("locked")
                or "STOP_LOCKED" not in final["status"]["inhibits"]
                or errors != int(bool(damage)) or (damage and "FAULT" not in final["status"]["inhibits"])
                or final["status"]["motor_output"] != "ZERO_CONFIRMED"
                or any(r["permit"] for r in results) or any(any(pwm) for _, pwm in writes)
                or not writes or writes[-1][0] != "exit"):
            raise AssertionError((count, kind, errors, acks, locks, writes, final))
        print(json.dumps(dict(echoes=count, damage=kind, errors=errors, inhibits=final["status"]["inhibits"],
                              acks=acks, locks=sorted(locks), writes=writes,
                              state=final["status"]["state"], motor=final["status"]["motor_output"])))


if __name__ == "__main__":
    check_serve(sys.argv[1])
