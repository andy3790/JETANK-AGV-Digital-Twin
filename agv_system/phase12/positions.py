"""Forward distinct PC overhead positions over one SSH session. No motion API."""
import argparse
import json
import os
from pathlib import Path
import select
import shlex
import subprocess
import sys
import threading
import time

from agv_system.phase11.field_plan import topic


def atomic(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(data)
    os.replace(str(tmp), str(path))


def relay(path):
    with path.open("x") as f:
        f.write("[]")
    seq, prev, data = 0, 0., b""
    deadline = time.monotonic() + 240
    try:
        while time.monotonic() < deadline and not path.with_suffix(".end").exists():
            now = time.monotonic()
            print(now, flush=True)
            until = now+.08
            while time.monotonic() < until:
                if not select.select([sys.stdin], [], [], max(0., until-time.monotonic()))[0]:
                    break
                chunk = os.read(sys.stdin.fileno(), 4096)
                if not chunk:
                    return
                lines = (data+chunk).split(b"\n")
                data = lines.pop()
                if len(data) > 200:
                    return
                for line in lines:
                    stamp, number, point = json.loads(line.decode("ascii"))
                    if (not prev < stamp <= now or type(number) is not int or number <= seq
                            or (point is not None and (not isinstance(point, list) or len(point) != 2
                            or not all(type(v) is int for v in point)))):
                        return
                    seq, prev = number, stamp
                    atomic(path, line.decode("ascii"))
    finally:
        atomic(path, "[]")


def camera(host, tag, log=None):
    import cv2
    from agv_system.phase11.lap import locate
    topic(tag)
    if host.startswith("-"):
        raise ValueError("SSH host")
    folder = os.getenv("JETANK_REMOTE_ROOT")
    base = shlex.quote(folder) if folder else '"$HOME/PJT"'
    remote = "cd " + base + " && python3 -B -u -m agv_system.phase12.positions --relay " + tag
    ssh = subprocess.Popen(["ssh", "-T", "-o", "ConnectTimeout=18", "-o",
                            "StrictHostKeyChecking=yes", "-o", "NumberOfPasswordPrompts=1",
                            host, remote], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    current = None
    done = threading.Event()

    def stream():
        last = 0
        try:
            for tick in ssh.stdout:
                sample = current
                if sample is None or sample[0] == last or time.monotonic()-sample[2] >= .30:
                    continue
                last, point, _ = sample
                ssh.stdin.write((json.dumps([float(tick), last, point])+"\n").encode())
                ssh.stdin.flush()
        finally:
            done.set()

    thread = threading.Thread(target=stream, daemon=True)
    thread.start()
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    try:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        previous, count = None, 0
        while not done.is_set():
            ok, bgr = cap.read()
            if not ok:
                raise RuntimeError("overhead camera")
            count += 1
            if count <= 8:
                continue
            point = locate(bgr, previous)
            if point and (previous or at_start(point)):
                previous = point
            current = (count, point, time.monotonic())
            if log is not None:
                print(json.dumps([round(current[2], 5), count, point]), file=log, flush=True)
            if count % 10 == 0:
                print(tag, count, point, flush=True)
    finally:
        cap.release()
        ssh.stdin.close()
        try:
            ssh.wait(4)
        except subprocess.TimeoutExpired:
            ssh.terminate()
    if ssh.returncode:
        raise SystemExit("observer closed unexpectedly")


def at_start(pt):
    return bool(pt and 837 <= pt[0] <= 1018 and 223 <= pt[1] <= 355)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--relay", action="store_true")
    group.add_argument("--host")
    parser.add_argument("--log", type=Path, help="PC only, exclusive JSONL of camera time, frame and centre")
    args = parser.parse_args()
    topic(args.tag)
    if args.relay:
        relay(Path("phase11") / (args.tag+".xy"))
    elif args.log:
        with args.log.open("x", encoding="utf8") as log:
            camera(args.host, args.tag, log)
    else:
        camera(args.host, args.tag)
