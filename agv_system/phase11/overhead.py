"""PC overhead display and lap evidence, no motor commands or image recording."""
import argparse
import json
from pathlib import Path
import os
import shlex
import subprocess
import threading
from time import monotonic

import cv2
from .lap import Lap, locate


def run(remote, tag, out):
    if not tag.isalnum() or not tag.isascii():
        raise ValueError("invalid trial ID")
    cv2.setNumThreads(1)
    folder = os.getenv("JETANK_REMOTE_ROOT")
    base = shlex.quote(folder) if folder else '"$HOME/PJT"'
    cmd = "cd " + base + "/phase11 && python3 -B -u lap_watch.py " + tag
    ssh = subprocess.Popen(["ssh", "-T", "-o", "ConnectTimeout=18", "-o",
                            "StrictHostKeyChecking=yes", "-o", "NumberOfPasswordPrompts=1",
                            remote, cmd], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    current = (0., "wait")
    terminal = threading.Event()
    def relay():
        try:
            for packet in ssh.stdout:
                stamp = float(packet)
                ts, state = current
                if ts and monotonic()-ts > .60:
                    state = "camera_timeout"
                ssh.stdin.write(("{} {}\n".format(stamp, state)).encode())
                ssh.stdin.flush()
                if state not in ("wait", "seen"):
                    break
        finally:
            terminal.set()
    worker = threading.Thread(target=relay, daemon=True)
    worker.start()
    cam = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    try:
        cam.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        lap, first, last, count = Lap(), monotonic(), 0., 0
        with out.open("x", encoding="utf8") as log:
            while monotonic()-first < 235:
                ok, frame = cam.read()
                if not ok:
                    raise RuntimeError("camera read failed")
                now = monotonic()
                count += 1
                if count <= 8:
                    continue
                pos = locate(frame, lap.previous)
                before = len(lap.history)
                status = lap.observe(now, pos)
                if lap.final or status == "seen" or not lap.origin:
                    current = now, status
                entry = [round(now-first, 3), pos, status, len(lap.history)]
                print(json.dumps(entry), file=log, flush=True)
                if now-last > 1.5 or len(lap.history) != before or lap.final:
                    label = lap.history[-1][0] if lap.history else "start"
                    print("VIEW", round(now-first, 1), pos, status, label, flush=True)
                    last = now
                if lap.final or terminal.is_set() or out.with_suffix(".end").exists():
                    if not lap.final:
                        current = now, "end"
                    terminal.wait(1.8)
                    for _ in range(16):
                        ok, f = cam.read()
                        if ok:
                            point = locate(f, lap.previous)
                            print(json.dumps([round(monotonic()-first, 3), point, "post", len(lap.history)]),
                                  file=log)
                    break
        print("GATES", lap.history, flush=True)
    finally:
        cam.release()
        ssh.stdin.close()
        try:
            ssh.wait(4)
        except subprocess.TimeoutExpired:
            ssh.terminate()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("remote")
    parser.add_argument("tag")
    parser.add_argument("out", type=Path)
    opts = parser.parse_args()
    run(opts.remote, opts.tag, opts.out)
