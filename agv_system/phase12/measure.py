"""Optional PC-only evaluation. No network, command or vehicle interfaces."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import time

import cv2
from agv_system.phase11.lap import locate
from .pads import detect, stable
from .straight import scan, orange_heading


def measure(base, tag, tracks=False):
    if not tag.isalnum():
        raise ValueError("trial id")
    stop = base/(tag+".end")
    if stop.exists():
        raise ValueError("old trial")
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    try:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        prev, count, readings = None, 0, []
        deadline = time.monotonic()+210
        missing = 0
        with ExitStack() as files:
            f = files.enter_context((base/(tag+".jsonl")).open("x"))
            if tracks:
                extra = files.enter_context((base/(tag+"-tracks.jsonl")).open("x"))
            while time.monotonic() < deadline and not stop.exists():
                ok, bgr = cap.read()
                if not ok:
                    raise RuntimeError("no camera")
                count += 1
                if count <= 8:
                    continue
                if len(readings) < 5:
                    readings.append(detect(bgr))
                    if len(readings) == 5:
                        pads = stable(readings)
                        print("PAD", pads, flush=True)
                        with (base/(tag+"-pads.json")).open("x") as padfile:
                            json.dump(pads, padfile)
                    continue
                point = locate(bgr, prev)
                if point:
                    prev = point
                    missing = 0
                elif tracks:
                    missing += 1
                    if missing >= 2:
                        # The next measurement must reacquire a unique target.
                        # Preserve all lost frames as null, never fill forward.
                        prev = None
                now = round(time.monotonic(), 5)
                print(json.dumps([now, count, point]), file=f, flush=True)
                if tracks:
                    print(json.dumps([now, count, *scan(bgr, point), orange_heading(bgr, point)]),
                          file=extra, flush=True)
                if count % 30 == 0:
                    print(count, point, flush=True)
    finally:
        cap.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("tag")
    parser.add_argument("--tracks", action="store_true")
    args = parser.parse_args()
    measure(args.folder, args.tag, args.tracks)
