"""Bounded, asynchronous lossless event clips for the Jetson notebook (Python 3.6)."""
from collections import deque
import io
import json
from pathlib import Path
import shutil
import threading
from zipfile import ZipFile

WINDOW_S = 3.0
MAX_PENDING_FRAMES = 96


def encode_png(bgr):
    try:
        from PIL import Image
    except ImportError:
        import cv2
        ok, data = cv2.imencode(".png", bgr)
        if not ok:
            raise IOError("PNG encoding failed")
        return data.tobytes()
    out = io.BytesIO()
    Image.fromarray(bgr[:, :, ::-1], "RGB").save(out, format="PNG", compress_level=1)
    return out.getvalue()


class ClipRecorder:
    def __init__(self, path, run_id, min_free_bytes, split):
        self.path = Path(path)
        self.run_id = run_id
        self.split = split
        self.min_free_bytes = min_free_bytes
        self.pending = deque()
        self.changed = threading.Condition()
        self.closed = False
        self.queued_frames = self.dropped = 0
        self.capture_all = False
        self.drop_ranges = []
        self.result = {}
        self.thread = threading.Thread(target=self._write, daemon=True)

    def frame(self, meta, bgr):
        # Camera.read owns a fresh array per frame. Preview draws onto a separate copy.
        with self.changed:
            if self.closed:
                return
            if self.queued_frames >= MAX_PENDING_FRAMES:
                self.dropped += 1
                frame = meta["frame"]
                if self.drop_ranges and self.drop_ranges[-1][1] == frame - 1:
                    self.drop_ranges[-1][1] = frame
                else:
                    self.drop_ranges.append([frame, frame])
                return
            self.queued_frames += 1
            self.pending.append(("frame", meta, bgr))
            self.changed.notify()

    def mark(self, event):
        with self.changed:
            if not self.closed:
                self.pending.append(("event", dict(event), None))
                self.changed.notify()

    def finish(self):
        with self.changed:
            self.closed = True
            self.changed.notify_all()

    def _items(self):
        while True:
            with self.changed:
                while not self.pending and not self.closed:
                    self.changed.wait()
                if not self.pending:
                    return
                item = self.pending.popleft()
                self.queued_frames -= int(item[0] == "frame")
            yield item

    def _write(self):
        recent = deque()
        saved, events = {}, []
        active_until = float("-inf")
        first = last = None
        partial = self.path.with_suffix(".zip.partial")
        try:
            with ZipFile(str(partial), "x", allowZip64=True) as archive:
                def save(meta, bgr):
                    uid = meta["frame"]
                    if uid in saved:
                        return
                    if len(saved) % 16 == 0 and shutil.disk_usage(str(self.path.parent)).free <= self.min_free_bytes:
                        raise IOError("clip_disk_space_low")
                    name = "frames/{:08d}.png".format(uid)
                    archive.writestr(name, encode_png(bgr))
                    saved[uid] = dict(meta, image=name)

                for kind, meta, bgr in self._items():
                    if kind == "event":
                        center = meta["event_mono_s"]
                        events.append(meta)
                        active_until = max(active_until, center + WINDOW_S)
                        for previous, raw in recent:
                            if abs(previous["capture_mono_s"] - center) <= WINDOW_S:
                                save(previous, raw)
                        continue
                    if self.capture_all:
                        save(meta, bgr)
                        stamp = meta["capture_mono_s"]
                        first = stamp if first is None else first
                        last = stamp
                        continue
                    stamp = meta["capture_mono_s"]
                    first = stamp if first is None else first
                    last = stamp
                    recent.append((meta, bgr))
                    # One extra camera interval accommodates an event posted after inference.
                    while recent and recent[0][0]["capture_mono_s"] < stamp - WINDOW_S - 0.25:
                        recent.popleft()
                    if stamp <= active_until:
                        save(meta, bgr)
                frames = [saved[k] for k in sorted(saved)]
                for event in events:
                    t = event["event_mono_s"]
                    event["frames"] = [f["frame"] for f in frames if abs(f["capture_mono_s"] - t) <= WINDOW_S]
                    event["truncated_before"] = first is None or first > t - WINDOW_S
                    event["truncated_after"] = last is None or last < t + WINDOW_S
                manifest = dict(schema_version=1, run_id=self.run_id, split=self.split, window_s=WINDOW_S,
                                dropped_frames=self.dropped, dropped_frame_ranges=self.drop_ranges,
                                capture_all=self.capture_all, frames=frames, events=events)
                archive.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False).encode("utf-8"))
            partial.replace(self.path)
            self.result = dict(file=self.path.name, frames=len(saved), events=len(events), dropped=self.dropped)
        except Exception as exc:
            self.result = dict(error=str(exc), partial=partial.name, frames=len(saved), dropped=self.dropped)
        finally:
            with self.changed:
                self.closed = True
                self.pending.clear()
                self.queued_frames = 0
