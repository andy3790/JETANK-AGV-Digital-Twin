"""A single latest-frame observation lane, independent of the Qt/MQTT control path."""
from datetime import datetime
import json
from base64 import b64decode
from math import isfinite
from pathlib import Path
from threading import Condition, Thread
from time import monotonic


class CameraFloor:
    def __init__(self):
        self.cv = Condition()
        self.generation = 0
        self.pending = self.latest = self.error = None
        self.done = False
        self.worker = Thread(target=self.run, name="camera-floor", daemon=True)
        self.worker.start()

    def reset(self):
        with self.cv:
            self.generation += 1
            self.pending = self.latest = None

    def put(self, seq, stamp, jpeg):
        with self.cv:
            self.pending = self.generation, seq, stamp, jpeg, monotonic()
            self.cv.notify()

    def run(self):
        try:
            from agv_system.phase12.floor import Floor, cv2
            cv2.setNumThreads(1)
            epoch = None
            revision = 0
            while True:
                with self.cv:
                    self.cv.wait_for(lambda: self.done or self.pending is not None)
                    if self.done:
                        return
                    version, seq, stamp, jpeg, received = self.pending
                    self.pending = None
                if epoch != version:
                    floor, epoch, last = Floor(camera_only=True), version, 0.
                try:
                    if not floor.add(seq, stamp, 0., 0., jpeg) or received-last < .145:
                        continue
                    last = received
                    scene = floor.scene()
                    revision += 1
                    with self.cv:
                        if version == self.generation:
                            self.latest = received, dict(scene, revision=revision, stale=False)
                except (ValueError, ArithmeticError, cv2.error):
                    continue
        except Exception as exc:
            self.error = str(exc)[:100]
            print("MAP_UNAVAILABLE", self.error, flush=True)

    def close(self):
        with self.cv:
            self.done = True
            self.cv.notify()
        self.worker.join(.5)


class Maps:
    """Three atomic, derived snapshots. Never archive a camera frame or reuse a vehicle pose."""
    def __init__(self, root=Path("phase12deploy")):
        self.root = Path(root)

    def file(self, slot):
        if slot == 0:
            return self.root / "last-floor.json"
        if slot not in (1, 2, 3):
            raise ValueError("map slot")
        return self.root / ("observed-%d.json" % slot)

    def save(self, slot, scene, heading):
        if not scene or not slot:
            raise ValueError("no active scene")
        data = dict(scene, version=2, stale=True, camera="", direction=heading,
                    saved=datetime.now().strftime("%m.%d  %H:%M"))
        path = self.file(slot)
        self.root.mkdir(exist_ok=True, parents=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, allow_nan=False), encoding="utf8")
        tmp.replace(path)

    def read(self, slot):
        path = self.file(slot)
        if not path.is_file():
            return
        if path.stat().st_size > 2000000:
            raise ValueError("oversized map")
        data = json.loads(path.read_bytes())
        if (not isinstance(data, dict) or data.get("version") != 2 or data["stale"] is not True
                or not isinstance(data["texture"], str) or type(data["frames"]) is not int):
            raise ValueError("invalid map")
        if not b64decode(data["texture"], validate=True).startswith(b"\xff\xd8"):
            raise ValueError("map texture")
        points = list(data["path"])
        for zone in data["zones"]:
            if (zone["key"] not in ("home","orange","green","purple","blue","red")
                    or type(zone["hits"]) is not int or len(zone["polygon"]) < 3):
                raise ValueError("map zone")
            points.extend([zone["center"], *zone["polygon"]])
        if not all(len(xy)==2 and all(isfinite(x) and -.1 <= x <= 1.1 for x in xy) for xy in points):
            raise ValueError("map coordinates")
        return dict(data, camera="", saved=data.get("saved","이전 관측"),
                    areas=[z["key"] for z in data["zones"]])
