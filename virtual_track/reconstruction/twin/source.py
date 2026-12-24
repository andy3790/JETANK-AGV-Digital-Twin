"""Paced H records, optionally passing through a 3B JPEG and a 4B state double."""
from time import monotonic, sleep

import cv2

from ..replay import Session


def recording(root, key, jpeg=False):
    session = Session(key, root=root)
    reports = session.iter_motors()
    pending = next(reports, None)
    for f in session.iter_frames():
        t = f["capture_mono_s"]
        batch = []
        while pending and t is not None and (pending["mono_s"] is None or pending["mono_s"] <= t):
            batch.append(dict(pending, session_key=key))
            pending = next(reports, None)
        console = dict(transport=True, current=True, zero_confirmed=False,
                       last_confirmed=None if t is None else f"REC {t:.3f} s",
                       state=dict(boot_id=key, connection_id="recording", environment_id="H",
                                  map_version=None, run_id=key, state_rev=0, drive_epoch=0,
                                  state="기록 · 제어 상태 미확인"))
        packet = dict(console=console, motors=batch)
        if not jpeg:
            packet.update(recorded=f)
        elif f["valid"]:
            stamp = dict(boot_id=key, frame_id=f["frame_id"], capture_ms=int(t * 1000),
                         capture_mono_s=t)
            packet.update(video=dict(stamp=stamp, jpeg=cv2.imencode(".jpg", f["bgr"])[1].tobytes()),
                          perception=dict(stamp, landmark=f["landmark"], path_px=f["path_px"]),
                          agv_now_ms=stamp["capture_ms"])
        yield t, packet


def paced(twin, generation, records, clock=monotonic, wait=sleep):
    start = first = None
    for serial, (t, packet) in enumerate(records):
        if t is not None:
            if first is None:
                first, start = t, clock()
            while generation == twin.generation:
                remaining = start + (t - first) - clock()
                if remaining <= 0:
                    break
                wait(min(.05, remaining))
        if generation != twin.generation:
            return
        twin.receive(generation, serial, **packet)
