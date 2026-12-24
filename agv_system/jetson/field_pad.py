"""Paired onsite control. Only the separate motor process imports JetBot."""
import argparse
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import select
import signal
import socket
import struct
import sys
from time import monotonic, sleep

from agv_system.control import StopReply
from agv_system.edge.motor import PAD_SIGNS, local_stop
from agv_system.transport.contract import FIELD_SESSION


def clock_ms():
    return int(monotonic() * 1000)


def check_output(kind, limit, left, right):
    if (not all(type(x) in (int, float) and math.isfinite(x) for x in (limit, left, right))
            or not 0 < limit <= 1 or max(abs(left), abs(right)) > limit):
        raise ValueError("invalid track limits")
    if kind == "road":
        floor = -round(min(.18, .45 * max(0., round(max(left, right), 6))), 6)
        if min(left, right) < floor:
            raise ValueError("invalid inner track")
    else:
        a, b = PAD_SIGNS[kind]
        if not 0 < a * left == b * right:
            raise ValueError("invalid pad direction")


class Tracks:
    """One writer. Expiration seals this drive epoch even if the link resumes."""
    def __init__(self, robot, clock=clock_ms):
        self.robot, self.clock = robot, clock
        self.epoch, self.sample = -1, -1
        self.until = self.kind = None
        self.stopped = False

    def zero(self):
        self.robot.stop()
        self.until = self.kind = None

    def expire(self):
        if self.until is not None and self.clock() >= self.until:
            self.zero()
            print("ZERO lease expired", self.epoch, flush=True)

    def accept(self, fields):
        self.expire()
        if fields == ["ping"]:
            return "alive"
        op, epoch, *data = fields
        if type(epoch) is not int or epoch < 0 or epoch < self.epoch:
            raise ValueError("stale drive epoch")
        if op == "stop" and not data:
            self.zero()
            self.epoch, self.sample, self.stopped = epoch, -1, True
            print("ZERO stop returned", epoch, flush=True)
            return "zero"
        if op != "run":
            raise ValueError("unknown motor request")
        sample, issued, until, kind, limit, left, right = data
        if (not all(type(x) is int for x in (sample, issued, until))
                or sample <= 0 or not 0 < until-issued <= (180 if kind == "road" else 150)):
            raise ValueError("invalid motor deadline")
        check_output(kind, limit, left, right)
        if epoch == self.epoch:
            if self.until is None:
                return "expired"
            if self.kind != kind or sample <= self.sample:
                raise ValueError("stale or changed motion")
        elif not self.stopped:
            raise ValueError("new epoch without a confirmed stop")
        now = self.clock()
        if not issued <= now < until or self.until is not None and now >= self.until:
            self.zero()
            return "expired"
        self.stopped = False
        self.epoch, self.sample, self.kind, self.until = epoch, sample, kind, until
        self.robot.set_motors(left, right)
        self.expire()
        return "applied" if self.until is not None else "expired"


def serve(conn, robot, exiting=lambda: False):
    tracks = Tracks(robot)
    poll = select.poll()
    poll.register(conn, select.POLLIN)
    conn.settimeout(.1)
    try:
        tracks.zero()
        conn.sendall(b"ready")
        while not exiting():
            tracks.expire()
            wait = 100 if tracks.until is None else max(0, tracks.until-clock_ms())
            events = poll.poll(wait)
            if not events:
                continue
            if events[0][1] & (select.POLLERR | select.POLLHUP | select.POLLNVAL):
                break
            raw = conn.recv(1024)
            if not raw or exiting():
                break
            result = tracks.accept(json.loads(raw.decode("ascii")))
            conn.sendall(result.encode("ascii"))
    finally:
        tracks.zero()
        print("ZERO worker exit", flush=True)


def exchange(conn, *fields):
    conn.sendall(json.dumps(fields, allow_nan=False).encode("ascii"))
    reply = conn.recv(32)
    if not reply:
        raise ConnectionError("motor worker closed")
    return reply.decode("ascii")


class FieldPort:
    """Consume only the accepted outputs of DriveService, before publishing ACKs."""
    def __init__(self, drive, motor, conn, exiting):
        if motor.auto_reply:
            raise ValueError("real stops must be acknowledged by the motor worker")
        self.drive, self.motor, self.conn, self.exiting = drive, motor, conn, exiting
        self.next_check = 0

    def apply(self, cycle):
        result = cycle.result
        for output in cycle.outputs:
            if output.reason == "stop":
                req = result.stop
                if req is None or req.stop_id != output.stop_id:
                    raise RuntimeError("unmatched stop")
                if exchange(self.conn, "stop", output.epoch) != "zero":
                    raise RuntimeError("stop was not confirmed")
                self.motor.reply(StopReply(req.stop_id, "stop_returned"))
            elif output.reason == "apply":
                p, s = output.permit, result.status
                if (not p or result.permit != p or result.stop or s.inhibits or not s.link_ok
                        or s.authority != "REMOTE" or output.epoch != s.drive_epoch
                        or not output.ms < output.until_ms <= p.expires_ms or self.exiting()):
                    raise RuntimeError("invalid field permission")
                if p.state == "MANUAL_ACTIVE" and p.mock_motion in PAD_SIGNS:
                    kind, index, limit = p.mock_motion, p.seq, p.max_pwm * p.throttle
                elif p.state == "AUTO_ACTIVE" and s.loss_policy == "STOP":
                    kind, index, limit = "road", p.frame_id, p.max_pwm
                else:
                    raise RuntimeError("unsupported field command")
                verdict = exchange(self.conn, "run", output.epoch, index, p.issued_ms,
                                   output.until_ms, kind, limit, *output.pwm)
                if verdict == "expired":
                    return False
                if verdict != "applied":
                    raise RuntimeError("unconfirmed drive output")
            elif output.reason in ("rejected", "revoked", "shutdown"):
                raise RuntimeError("motor output withdrawn")
        return True

    def step(self, now, *events):
        if now >= self.next_check:
            if exchange(self.conn, "ping") != "alive":
                raise ConnectionError("no motor worker")
            self.next_check = now + 500
        cycle = self.drive.step(*events)
        if not self.apply(cycle):
            cycle = self.drive.step(local_stop("FIELD_EXPIRED"))
            self.apply(cycle)
        return cycle.result


def address():
    if not FIELD_SESSION:
        raise RuntimeError("missing field session")
    return "\0jetank-pad-" + FIELD_SESSION


def peer(conn):
    pid, uid, _ = struct.unpack("3i", conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
    if uid != os.getuid() or uid == 0:
        raise RuntimeError("unexpected local peer")
    return pid


@contextmanager
def field_channel():
    if os.access("/dev/i2c-1", os.W_OK):
        raise RuntimeError("camera process must not have motor access")
    with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as listener:
        listener.bind(address())
        listener.listen(1)
        listener.settimeout(25.)
        conn, _ = listener.accept()
        with conn:
            peer(conn)
            conn.settimeout(12.)
            if conn.recv(32) != b"ready":
                raise RuntimeError("motor startup failed")
            conn.settimeout(.15)
            print("FIELD ready, driver stopped", flush=True)
            yield conn


def hardware():
    # Use the Phase 12 import path without loading the JetBot camera singleton.
    import importlib.util
    import types
    pkg = types.ModuleType("jetbot")
    pkg.__path__ = list(importlib.util.find_spec("jetbot").submodule_search_locations)
    sys.modules["jetbot"] = pkg
    from jetbot.robot import Robot
    return Robot()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--onsite-spotter", action="store_true", required=True)
    parser.parse_args()
    if not os.access("/dev/i2c-1", os.W_OK) or os.access("/dev/video0", os.W_OK):
        raise RuntimeError("motor process requires the dedicated I2C group")
    done = False

    def finish(*args):
        nonlocal done
        done = True

    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, finish)
    with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as conn:
        until = monotonic() + 35.
        while not done:
            try:
                conn.connect(address())
                break
            except ConnectionRefusedError:
                if monotonic() >= until:
                    raise
                sleep(.1)
        if done or peer(conn) != int(Path("bridge.pid").read_text()):
            raise RuntimeError("not the active bridge")
        # Deployed as <mount>/edge9b/agv_system/jetson/field_pad.py.
        root = Path(__file__).resolve().parents[3]
        sys.path.append(str(root / "agv_system/phase12"))
        from worker import motor_lock
        with motor_lock(root / "jetson9d/road.engine"):
            serve(conn, hardware(), lambda: done)


if __name__ == "__main__":
    main()
