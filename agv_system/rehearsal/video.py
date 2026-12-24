"""Measure approved 7B replay, JPEG doubles, and synthetic loss scenarios."""

from collections import Counter
from itertools import islice
from time import perf_counter_ns

import cv2
import numpy as np

from virtual_track.reconstruction.twin import Twin, recording
from virtual_track.reconstruction.twin.test_twin import network, sample

from .metrics import clock_info, distribution, process_sample, write_json


class MeteredTwin(Twin):
    def apply(self, frame, pose, observation):
        self.pose = {k: pose[k] for k in ("valid", "confidence", "reason", "source")}
        return super().apply(frame, pose, observation)


def synthetic(kind):
    rng = np.random.default_rng(18)
    texture = rng.integers(120, 250, (300, 224), dtype=np.uint8)
    for index in range(34):
        t = .05 * (index + 1)
        if kind == "fixed_control":
            phase, shift = "fixed_control", 0
        else:
            phase, shift = ("stationary", 0) if index < 8 else ("moving", index - 7)
        link = "new" if kind != "fixed_control" and index >= 24 else "c"
        packet = sample(index + 1, link=link)
        network(packet)
        if kind != "fixed_control" and 16 <= index < 22:
            packet.pop("video")
            phase = "frame_drop"
        elif kind != "fixed_control" and 22 <= index < 24:
            packet["console"]["transport"] = False
            phase = "disconnect"
        else:
            if index >= 24 and kind != "fixed_control":
                phase = "reconnect"
            if kind == "sparse":
                image = np.full((224, 224), 220, np.uint8)
                image[:, 105+shift:112+shift] = 0
            else:
                image = texture[shift:shift+224].copy()
            bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            packet["video"]["jpeg"] = cv2.imencode(".jpg", bgr)[1].tobytes()
        packet.pop("observation", None)
        yield t, phase, packet


def recorded(handoff, key, jpeg, limit):
    last_motion = "unknown"
    for t, packet in islice(recording(handoff, key, jpeg=jpeg), limit):
        for event in packet["motors"]:
            if event["action"] in {"set_motors_returned", "stop_returned", "already_stopped"}:
                pwm = event["left_pwm"], event["right_pwm"]
                if all(value is not None for value in pwm):
                    last_motion = "return_nonzero" if any(pwm) else "return_zero"
        if jpeg:
            packet.pop("motors")
        yield t, last_motion, packet


def track(inputs, mode):
    now = 0.0
    callback = []
    twin = MeteredTwin(destination=callback.append, clock=lambda: now)
    generation = twin.switch(mode)
    rows = []
    for serial, (capture, phase, packet) in enumerate(inputs):
        if capture is not None:
            if rows and capture <= now:
                raise ValueError("capture time is not strictly increasing")
            now = capture
        twin.pose = None
        before = twin.viewer.accumulated_frames
        prior_scope = twin.scope
        start = perf_counter_ns()
        mapped = twin.receive(generation, serial, **packet)
        applied = perf_counter_ns()
        snap = twin.snapshot(twin.version)
        displayed = perf_counter_ns()
        frames = twin.viewer.accumulated_frames
        if not mapped and (snap["robot"] or snap["enabled"]
                           or (prior_scope == twin.scope and frames != before)):
            raise AssertionError((serial, snap["status"]))
        if not snap["robot"]:
            try:
                twin.request("stop-B", snap["context"])
            except PermissionError:
                pass
            else:
                raise AssertionError("request accepted without pose")
        rows.append(dict(serial=serial, frame_id=snap["frame"], capture_s=capture,
                         phase=phase, status=snap["status"],
                         pose=twin.pose, displayed_pose=snap["robot"] is not None,
                         request_enabled=snap["enabled"], scope_reset=prior_scope != twin.scope,
                         observed_pixels=snap["info"]["observed_pixels"], frames=frames,
                         has_input=bool(packet.get("video") or packet.get("recorded")),
                         gap_count=snap["gaps"], receive_start_ns=start,
                         receive_end_ns=applied, snapshot_end_ns=displayed,
                         process_ms=(applied-start)/1e6, snapshot_ms=(displayed-start)/1e6))
    if callback:
        raise AssertionError("unexpected destination callback")
    return rows


def summarize(rows):
    outages = []
    loss = None
    for row in rows:
        capture = row["capture_s"]
        if capture is None:
            continue
        if not row["displayed_pose"]:
            if loss is None:
                loss = dict(start_s=capture, start_serial=row["serial"],
                            end_s=capture, scope_reset=False)
            loss["end_s"] = capture
            loss["scope_reset"] |= row["scope_reset"]
        elif loss is not None:
            outages.append(dict(loss, recovery_s=capture-loss["start_s"],
                                new_origin=row["scope_reset"] or loss["scope_reset"]))
            loss = None
    if loss is not None:
        outages.append(dict(loss, recovery_s=None, new_origin=None))
    return dict(n=len(rows), visible_count=sum(r["displayed_pose"] for r in rows),
                visible_rate=sum(r["displayed_pose"] for r in rows)/len(rows) if rows else None,
                statuses=Counter(r["status"] for r in rows),
                pose_reasons=Counter(r["pose"]["reason"] for r in rows if r["pose"]),
                by_phase={phase: Counter(r["status"] for r in rows if r["phase"] == phase)
                          for phase in dict.fromkeys(r["phase"] for r in rows)},
                no_input=sum(not r["has_input"] for r in rows),
                max_gap_counter=max((r["gap_count"] for r in rows), default=0),
                confidence=distribution(r["pose"]["confidence"] for r in rows if r["pose"]),
                processing_ms=distribution(r["process_ms"] for r in rows),
                pc_snapshot_ms=distribution(r["snapshot_ms"] for r in rows),
                outage_count=len(outages),
                longest_loss_s=max((o["recovery_s"] if o["recovery_s"] is not None
                                    else o["end_s"]-o["start_s"] for o in outages), default=0),
                recovery_ms=distribution(o["recovery_s"]*1000 for o in outages
                                         if o["recovery_s"] is not None),
                same_scope_recoveries=sum(o["new_origin"] is False for o in outages),
                new_origin_recoveries=sum(o["new_origin"] is True for o in outages),
                unrecovered_count=sum(o["recovery_s"] is None for o in outages),
                timeout_frames=sum(r["status"] == "video_timeout" for r in rows), outages=outages)


def measure(root, handoff, sessions, limit=None):
    root.mkdir()
    cases = [(key + suffix, "double" if jpeg else "replay", recorded(handoff, key, jpeg, limit))
             for key in sessions for suffix, jpeg in (("-replay", False), ("-jpeg", True))]
    cases.extend((kind, "live", synthetic(kind)) for kind in ("sparse", "textured", "fixed_control"))
    result = {}
    for case, mode, inputs in cases:
        before = process_sample()
        rows = track(inputs, mode)
        result[case] = dict(summarize(rows), mode=mode, pc_before=before, pc_after=process_sample())
        write_json(root / (case + ".json"), rows)
    write_json(root / "summary.json", result)
    write_json(root / "clock.json", clock_info())
    return result
