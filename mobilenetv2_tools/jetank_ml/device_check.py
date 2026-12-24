"""Jetbot camera inference diagnostics only. Never constructs a Robot."""
from datetime import datetime
from pathlib import Path
import queue
import time
import numpy as np

from .common import action_conditioned, read_json, require_new, write_json
from .motion import candidates
from .nano import TRTRunner, percentiles, probe
from .preprocess import preprocess, probabilities


def camera_check(engine, output, seconds=20, display_every=10, display=None, source="jetbot"):
    if not 0 < seconds <= 3600 or display_every < 1 or source not in ("jetbot", "gstreamer"):
        raise ValueError("Invalid diagnostic duration/display interval/camera source")
    require_new(output)
    runner = TRTRunner(engine)
    spec = runner.spec
    motions = candidates(spec, [0., 0.])[None] if action_conditioned(spec) else None
    directory = Path(output)
    directory.mkdir(parents=True)
    camera, callback = None, None
    frames = queue.Queue(maxsize=1)
    elapsed, count = [], 0
    report = {"status": "running", "mode": "stationary_camera_no_motors", "source": source,
              "ego_state": [0., 0.], "ego_state_source": "stationary_test_assumption_not_odometry",
              "trained_tasks": runner.meta.get("trained_tasks", []),
              "single_head_study": runner.meta.get("single_head_study"), "environment": probe()}
    write_json(directory / "session.json", report)
    try:
        if source == "jetbot":
            from jetbot import Camera
            camera = Camera.instance(width=224, height=224)
            def callback(change):
                item = (np.asarray(change["new"]).copy(), time.monotonic())
                try:
                    frames.get_nowait()
                except queue.Empty:
                    pass
                try:
                    frames.put_nowait(item)
                except queue.Full:
                    pass
            camera.observe(callback, names="value")
        else:
            from .live import GstCamera
            camera = GstCamera()
        start = time.monotonic()
        with (directory / "predictions.jsonl").open("w", encoding="utf-8") as log:
            while time.monotonic() - start < seconds:
                if source == "jetbot":
                    try:
                        bgr, arrived = frames.get(timeout=2.)
                    except queue.Empty:
                        raise RuntimeError("No new camera callback for 2 seconds")
                else:
                    bgr, arrived, _ = camera.read()
                t = time.perf_counter()
                outputs = runner(preprocess(bgr, spec, "BGR"), motions)
                ms = (time.perf_counter()-t)*1000
                elapsed.append(ms)
                c, points, visibility, road = probabilities(outputs)
                record = {"index": count, "preprocess_inference_ms": ms,
                          "callback_to_result_ms": (time.monotonic()-arrived)*1000,
                          "collision": c[0].tolist(), "waypoints_px": points[0].tolist(),
                          "waypoint_visible": visibility[0].tolist(), "road_visible": float(road[0, 0])}
                import json
                log.write(json.dumps(record, allow_nan=False)+"\n")
                log.flush()
                count += 1
                if display is not None and (count-1) % display_every == 0:
                    display(bgr[:, :, ::-1], record)
        report.update(status="complete", frames=count, preprocess_inference_ms=percentiles(elapsed),
                      timing_scope="host inference and callback latency; Jetbot callback is not exposure timestamp")
    except BaseException as exc:
        report.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", error=str(exc), frames=count)
        raise
    finally:
        if camera is not None:
            try:
                if callback is not None:
                    camera.unobserve(callback, names="value")
            finally:
                if source == "jetbot":
                    camera.stop()
                else:
                    camera.close()
        write_json(directory / "session.json", report)
    return report
