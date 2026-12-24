"""Measure video faults on PC loopback using recorded images and MotorDouble."""

import argparse
from contextlib import ExitStack
from dataclasses import asdict
from hashlib import file_digest
from itertools import islice, pairwise
import json
from math import ceil
from pathlib import Path
import platform
from queue import Queue
from threading import Event, Thread
from time import monotonic, monotonic_ns

import cv2

from agv_system.control import Connected, Message
from agv_system.edge import DriveService, Frame, FrameFeed, MotorDouble, monotonic_ms
from agv_system.edge.replay import images

from . import DisplayTracker, VideoPublisher, VideoReceiver


BOOT = "3B-replay"
PERIOD = .050
COUNT = 100
FAULT_START, FAULT_END = 1.5, 3.5


def distribution(values):
    values = sorted(values)
    if not values:
        return None
    return dict(n=len(values), p50=values[ceil(len(values) * .5) - 1],
                p95=values[ceil(len(values) * .95) - 1], max=values[-1])


def play(drive, feed, rows, stop, origin):
    remaining = iter(rows)
    sequence = 0
    next_frame = origin
    tick = None
    next_echo = monotonic()
    linked = False

    def batch():
        nonlocal sequence, next_frame, tick, next_echo, linked
        now = monotonic()
        if now >= next_frame:
            sample = next(remaining, None)
            if sample is None:
                stop.set()
            else:
                row, bgr = sample
                captured = monotonic_ns() / 1_000_000_000
                feed.offer(Frame(BOOT, row["frame"], int(captured * 1000), bgr,
                                 row["camera_pts_ns"], captured))
                next_frame = max(origin + (sequence + 1) * PERIOD, now + .005)
                sequence += 1
        result = drive.result
        if result.tick:
            tick = result.tick.tick_id
        if tick is None:
            return ()
        link = dict(boot_id=BOOT, connection_id="video-check", session_id="screen", tick_id=tick)
        if not linked:
            linked = True
            return (Message("cmd/control", dict(link, op="CLAIM", command_id="claim",
                                                expected_rev=result.status.state_rev)),)
        if now >= next_echo:
            next_echo = now + .1
            return (Message("link/echo", link),)
        return ()

    drive.start(locked=False, checks_ok=True)
    drive.step(Connected("video-check"))
    drive.run(batch, stop)


def pull_frames(mode, subscription, stop, origin, metrics):
    with ExitStack() as active:
        publisher = active.enter_context(VideoPublisher(subscription))
        receiver = VideoReceiver(publisher.address)
        tracker = DisplayTracker(BOOT)
        paused = False
        while not stop.is_set():
            elapsed = monotonic() - origin
            if mode == "sender_stop" and elapsed >= FAULT_START and not paused:
                active.close()
                paused = True
            try:
                frame = receiver.pull()
            except (OSError, EOFError):
                metrics["pull_failures"] += 1
                frame = None
            if frame is not None and tracker.receive(frame):
                metrics["receiver_max_pending"] = max(metrics["receiver_max_pending"],
                                                      tracker.pending_count)
                metrics["received"].append((frame.stamp.frame_id,
                                            monotonic_ms() - frame.stamp.capture_ms))
                if mode != "display_freeze" or not FAULT_START <= elapsed < FAULT_END:
                    # This decodes the pixels. Returning from decode is the display double.
                    frame.decode_rgb()
                    report = tracker.mark_displayed(frame)
                    if report:
                        metrics["displayed"].append((report.stamp.frame_id,
                                                     report.displayed_ms - report.stamp.capture_ms))
            if (mode in ("display_freeze", "sender_stop") and
                    FAULT_START + .4 <= elapsed < FAULT_END):
                metrics["fault_checks"].append((frame is not None, tracker.view_frame_id(BOOT)))
            delay = .220 if mode == "slow_receiver" else .010
            stop.wait(max(delay, .100) if paused else delay)
    metrics["publisher"] = asdict(publisher.stats)


def trial(mode, rows, *, serve=None):
    stop, records, feed = Event(), Queue(4096), FrameFeed()
    origin = monotonic() + .20
    metrics = dict(received=[], displayed=[], fault_checks=[], pull_failures=0,
                   receiver_max_pending=0)
    worker_errors = []

    def receive(subscription):
        try:
            pull_frames(mode, subscription, stop, origin, metrics)
        except Exception as exc:
            worker_errors.append(exc)
            stop.set()

    def unused_policy():
        raise AssertionError("the control loop stays in STANDBY")

    with DriveService(BOOT, frames=feed, motor=MotorDouble(), records=records,
                      clock=monotonic_ms, policy_factory=unused_policy) as drive, ExitStack() as stack:
        worker = None
        if serve:
            publisher = stack.enter_context(VideoPublisher(drive.subscribe(), serve))
            print(json.dumps(dict(address=publisher.address, boot_id=BOOT)), flush=True)
            origin = monotonic() + 2
        elif mode != "baseline":
            worker = Thread(target=receive, args=(drive.subscribe(),))
            worker.start()
        try:
            play(drive, feed, rows, stop, origin)
        finally:
            stop.set()
            if worker:
                worker.join()
    if worker_errors:
        raise RuntimeError("replay receiver failed") from worker_errors[0]

    cycles = [records.get_nowait() for _ in range(records.qsize())]
    live = [c for c in cycles if origin + .25 <= c.ms / 1000 < origin + len(rows) * PERIOD]
    ticks = [c.ms for c in live if c.result.tick is not None]
    captured = {c.view.frame_id for c in cycles if c.view}
    received, displayed = metrics["received"], metrics["displayed"]
    checks = metrics["fault_checks"]
    assert len(captured) == len(rows) and len(ticks) > 1
    assert all(c.result.status.link_ok for c in live)
    assert all(not any(w.pwm) for c in cycles for w in c.outputs)
    assert len(displayed) <= len(received) <= len(captured)
    assert all(fid in captured for fid, _ in received)
    if mode == "normal":
        assert len(displayed) > len(rows) / 2
    if mode == "slow_receiver":
        assert 0 < len(displayed) < len(rows) / 2
    if mode in ("sender_stop", "display_freeze"):
        assert checks and all(view is None for _, view in checks)
        assert any(got_frame for got_frame, _ in checks) == (mode == "display_freeze")
        if mode == "display_freeze":
            assert displayed[-1][0] > rows[-10][0]["frame"]
    return dict(
        mode=mode, accepted=len(captured), received=len(received), presented_double=len(displayed),
        receive_loss_pct=round(100 * (1 - len(received) / len(captured)), 2) if worker else None,
        presentation_loss_pct=round(100 * (1 - len(displayed) / len(captured)), 2) if worker else None,
        capture_to_receive_ms=distribution(delay for _, delay in received),
        capture_to_present_double_ms=distribution(delay for _, delay in displayed),
        control_cycle_ms=distribution(b.ms - a.ms for a, b in pairwise(live)),
        control_tick_ms=distribution(b - a for a, b in pairwise(ticks)),
        echo_link_ok_cycles=len(live), unavailable_view_checks=len(checks),
        pulls_with_frame_during_fault_checks=sum(got for got, _ in checks),
        receiver_max_pending=metrics["receiver_max_pending"], receiver_frame_queue_capacity=0,
        pull_failures=metrics["pull_failures"], publisher=metrics.get("publisher"),
    )


def input_hash(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    options = parser.add_mutually_exclusive_group(required=True)
    options.add_argument("--output", type=Path)
    options.add_argument("--serve", nargs=2, metavar=("IP", "PORT"))
    parser.add_argument("--frames", type=int, default=COUNT)
    args = parser.parse_args()
    if not 100 <= args.frames <= 300:
        parser.error("--frames must be between 100 and 300")
    cv2.setNumThreads(1)
    rows = [(dict(frame=row["frame"], camera_pts_ns=row["camera_pts_ns"]), bgr)
            for row, bgr in islice(images(args.session), args.frames)]
    if len(rows) != args.frames:
        parser.error("not enough recorded frames")
    if args.serve:
        host, port = args.serve
        trial("preview", rows, serve=(host, int(port)))
        return
    inputs = sorted((*args.session.glob("*.jsonl.gz"), *args.session.glob("*.clips.zip")))
    report = dict(platform=platform.platform(), python=platform.python_version(), opencv=cv2.__version__,
                  session=args.session.name, source_sha256={p.name: input_hash(p) for p in inputs},
                  clock="same-PC monotonic; capture timestamps assigned at playback input",
                  cases=[trial(mode, rows) for mode in
                         ("baseline", "normal", "slow_receiver", "sender_stop", "display_freeze")])
    baseline = report["cases"][0]
    for case in report["cases"]:
        for field in ("control_cycle_ms", "control_tick_ms"):
            case[field + "_delta_from_baseline"] = {
                k: case[field][k] - baseline[field][k] for k in ("p50", "p95", "max")
            }
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
