"""Single PC consumer of ordered, read-only observations."""
from collections import deque
from dataclasses import asdict, is_dataclass
from threading import RLock
from time import monotonic

import cv2
import numpy as np

from ..pose import estimate_poses
from ..viewer import Viewer
from .layers import encode, layers, navigation, point, polygons

SCOPE = ("boot_id", "connection_id", "environment_id", "map_version", "run_id")
STAMP = ("boot_id", "frame_id", "capture_ms")
CONFIDENCE = 0.20


def fields(item):
    return asdict(item) if is_dataclass(item) else item


def unpack(video, session):
    v = fields(video)
    stamp = v["stamp"]
    number, ms = stamp["frame_id"], stamp["capture_ms"]
    if not all(type(x) is int and x >= 0 for x in (number, ms)):
        raise ValueError("stamp")
    t = stamp.get("capture_mono_s")
    if t is not None and int(t * 1000) != ms:
        raise ValueError("stamp")
    jpeg = v["jpeg"]
    if not isinstance(jpeg, bytes) or not 0 < len(jpeg) <= 128 * 1024:
        raise ValueError("jpeg")
    image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.shape != (224, 224, 3):
        raise ValueError("jpeg")
    return dict(session_key=session, frame_id=number, capture_mono_s=t if t is not None else ms / 1000,
                capture_ms=ms, bgr=image, valid=True, path_px=None, landmark=None)


class MotorBatch(deque):
    """1C polls again after a temporarily empty batch of ordered returns."""

    def __iter__(self):
        return self

    def __next__(self):
        if not self:
            raise StopIteration
        return self.popleft()


class Twin:
    """Serialize calls from a PC worker. Only a live, explicit destination sink may write."""

    _request_source = "observed"

    def __init__(self, destination=None, clock=monotonic):
        self.lock = RLock()
        self.clock, self.destination = clock, destination
        self.generation = 0
        self.version = 0
        # Map revisions outlive the camera origin, connection and run.
        self.graph_history = {}
        self.switch("live")

    def switch(self, mode):
        if mode not in ("replay", "double", "live"):
            raise ValueError("source")
        with self.lock:
            self.generation += 1
            self.mode = mode
            self.retired = set()
            self.finished_runs = set()
            self.latest_revision = {}
            self.serial = -1
            self.clear(None)
            return self.generation

    def clear(self, scope):
        self.scope = scope
        self.state = {}
        self.last = self.frame_at = self.confirmed = None
        self.last_frame = self.last_capture = None
        self.viewer = Viewer()
        self.zones = deque(maxlen=128)
        self.frame_buffer, self.motor_buffer = deque(), MotorBatch()
        # 1C reads exactly one frame per yield. Its motor cursor can poll again
        # after an empty batch. Supply returns through this capture only.
        self.estimator = estimate_poses(iter(self.frame_buffer.popleft, None),
                                        self.motor_buffer, "landmark")
        self.nav = self.robot = self.camera = self.cache = None
        self.sent = set()
        self.status = "empty"
        self.gaps = 0
        self.bridge = self.zero = False
        self.version += 1

    def hold(self, reason):
        self.robot = self.camera = None
        self.status = reason
        self.version += 1
        return False

    def receive(self, generation, serial, console, video=None, observation=None,
                graph=None, plan=None, *, agv_now_ms=None, registration=None,
                perception=None, recorded=None, motors=(), received_at=None):
        """One aligned 4B snapshot + optional 3B, 5A and 7A objects. No clock subtraction across hosts."""
        with self.lock:
            if generation != self.generation or type(serial) is not int or serial <= self.serial:
                return False
            now = self.clock()
            if received_at is not None and not 0 <= now - received_at < .3:
                return False
            if not (console.get("transport") is True and console.get("current") is True):
                self.serial = serial
                self.last = None
                self.bridge = False
                self.nav = None
                return self.hold("disconnected")
            state = console["state"]
            scope = tuple(state.get(k) for k in SCOPE)
            boot, link, env, _, run = scope
            if (scope in self.retired or run in self.finished_runs
                    or not boot or not link or type(state.get("state_rev")) is not int
                    or state["state_rev"] < self.latest_revision.get(boot, -1)):
                return False
            self.latest_revision[boot] = state["state_rev"]
            self.serial = serial
            if self.scope and self.scope[-1] != run:
                self.finished_runs.add(self.scope[-1])
            if not run or not env:
                if self.scope:
                    self.clear(None)
                self.confirmed = console.get("last_confirmed")
                return self.hold("no_run")
            if scope != self.scope:
                if self.scope:
                    self.retired.add(self.scope)
                self.clear(scope)
            self.last = now if received_at is None else received_at
            self.confirmed = console.get("last_confirmed")
            self.state = {k: state.get(k) for k in (*SCOPE, "mission_id", "state", "state_rev", "drive_epoch")}
            self.zero = console.get("zero_confirmed") is True
            self.bridge = console.get("destination_available") is True
            if graph is not None:
                try:
                    registered = None
                    if registration and all(registration.get(k) == state[k] for k in SCOPE):
                        registered = registration.get("ref")
                    nav = navigation(graph, plan, state, registered)
                    key = (env, state["map_version"], nav["source"])
                    revision = nav["revision"]
                    blocked = frozenset(e["id"] for e in nav["edges"] if e["status"] == "blocked")
                    floor, previous = self.graph_history.get(key, (-1, None))
                    if revision < floor or (revision == floor and blocked != previous):
                        self.nav = None
                        return self.hold("old_graph")
                    self.graph_history[key] = revision, blocked
                    self.nav = nav
                    if plan is not None and (
                            plan.get("schema") != "navigation/preview/1"
                            or plan.get("approved") is not False
                            or any(plan.get(k) != graph[k] for k in ("revision", "source"))
                            or any(plan.get(k) != state[k] for k in
                                   ("environment_id", "map_version", "boot_id", "run_id"))):
                        return self.hold("old_plan")
                except (KeyError, TypeError, ValueError):
                    self.nav = None
                    return self.hold("map_mismatch")
            elif self.nav:
                self.nav = None
            if recorded is not None and self.mode == "replay":
                frame = recorded
            elif video is None:
                return self.hold("missing_frame")
            else:
                try:
                    stamp = fields(video)["stamp"]
                    if (stamp["boot_id"] != scope[0] or type(agv_now_ms) is not int
                            or not 0 <= agv_now_ms - stamp["capture_ms"] < 300):
                        return self.hold("stale_frame")
                    frame = unpack(video, scope[4])
                    if perception and all(perception.get(k) == stamp[k] for k in STAMP):
                        frame.update(path_px=perception.get("path_px"), landmark=perception.get("landmark"))
                except (KeyError, TypeError, ValueError, cv2.error):
                    return self.hold("invalid_video")
            t, fid = frame["capture_mono_s"], frame["frame_id"]
            if t is None or (self.last_frame is not None and
                             (fid <= self.last_frame or t <= self.last_capture)):
                return self.hold("late_frame")
            if self.last_frame is not None:
                self.gaps += fid - self.last_frame - 1
            self.last_frame, self.last_capture = fid, t
            self.frame_at = self.last
            self.frame_buffer.append(frame)
            if self.mode != "live":
                self.motor_buffer.extend(motors)
            pose = next(self.estimator)
            return self.apply(frame, pose, fields(observation))

    def apply(self, frame, pose, observation):
        weak = pose["valid"] and pose["confidence"] < CONFIDENCE
        if weak:
            pose = dict(pose, valid=False, reason="low_confidence")
        self.viewer.render_step(frame, pose)
        s = self.viewer.status
        self.robot = None
        self.camera = encode(frame["bgr"], ".jpg") if s["has_image"] else None
        self.status = s["map_reason"] or "mapped"
        if s["robot_visible"]:
            self.robot = [*point(pose["x_W"], pose["y_W"]), pose["yaw_rad"]]
        if s["state"] == "mapped" and observation:
            ms = frame.get("capture_ms", int(frame["capture_mono_s"] * 1000))
            key = (self.scope[0], frame["frame_id"], ms)
            if tuple(observation.get(k) for k in STAMP) == key:
                try:
                    self.zones.extend(list(polygons(observation, pose)))
                except (KeyError, TypeError, ValueError):
                    self.status = "invalid_area"
        self.version += 1
        self.cache = None
        return s["state"] == "mapped"

    def snapshot(self, since=None):
        with self.lock:
            now = self.clock()
            online = self.last is not None and (self.mode == "replay" or now - self.last < .5)
            fresh = online and self.frame_at is not None and (
                self.mode == "replay" or now - self.frame_at < .3)
            status = self.status
            if self.scope and not online:
                status = "disconnected"
            elif self.robot and not fresh:
                status = "video_timeout"
            bridge = bool(online and self.mode == "live" and self.destination and self.bridge)
            enabled = bool(bridge and fresh and self.robot and self.nav and self.state["map_version"]
                           and self.zero and self.state["state"] in ("STANDBY", "AUTO_READY")
                           and self.state["mission_id"] is None and self.status == "mapped"
                           and self.nav["source"] == self._request_source)
            context = [self.generation, *self.scope, self.state["state_rev"], self.state["drive_epoch"],
                       self.nav["source"] if self.nav else None,
                       self.nav["revision"] if self.nav else None] if self.scope else []
            result = dict(mode=self.mode, version=self.version, status=status, online=online,
                          confirmed=self.confirmed, zero=online and self.zero,
                          frame=self.last_frame, gaps=self.gaps,
                          state=self.state, robot=self.robot if fresh else None,
                          camera=self.camera if fresh else None, nav=self.nav, bridge=bridge,
                          simulation=self._request_source == "synthetic",
                          enabled=enabled, context=context, info=self.viewer.status)
            if since != self.version:
                if self.cache is None:
                    self.cache = layers(self.viewer, self.zones)
                result["layers"] = self.cache
            return result

    def request(self, stop_id, context):
        with self.lock:
            snap = self.snapshot(self.version)
            if (not snap["enabled"] or context != snap["context"]
                    or stop_id not in [n["stop"] for n in self.nav["stops"]]):
                raise PermissionError("preview only")
            key = (*context, stop_id)
            if key in self.sent:
                raise PermissionError("already requested")
            self.sent.add(key)
            intent = dict(self.state, destination_id=stop_id, revision=self.nav["revision"])
        # No automatic retry, even on uncertain delivery. RPi must revalidate.
        return self.destination(intent)
