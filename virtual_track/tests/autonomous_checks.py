# SPDX-License-Identifier: GPL-3.0-or-later
"""Run in a disposable visible Blender: API-driven live GPU integration checks."""
import json
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import bpy
from collect import prepare_sample
from geometry import load_config, sample_layout
from model_bridge import default_model

OUT = ROOT.parent / ".validation/autonomous_ui"
OUT.mkdir(parents=True, exist_ok=True)
config = load_config()
config["track"]["routes"] = ["outer"]
frame = prepare_sample(config, sample_layout(config, 20261114), "on_track", 20361114)
import panel
import interactive_preview as live

window = bpy.context.window
area = next(a for a in window.screen.areas if a.type == "VIEW_3D")
region = next(r for r in area.regions if r.type == "WINDOW")
scene = window.scene
manager = live.session()
report = {"blender": bpy.app.version_string, "method": "Blender operators and actual viewport GPU frames"}
area.spaces.active.show_region_ui = True
scene.pjt8_model_file = default_model()
scene.pjt8_auto_seconds = 1.
scene.pjt8_auto_stall = .4


def call(operator):
    with bpy.context.temp_override(window=window, area=area, region=region):
        return operator()


def wait_for(predicate, timeout=90.):
    start = time.perf_counter()
    while not predicate():
        assert time.perf_counter() - start < timeout, ("timeout", scene.pjt8_auto_status, scene.pjt8_preview_status)
        yield .05


def steps():
    yield 1.
    assert call(bpy.ops.pjt8.autonomous) == {"RUNNING_MODAL"}
    run = manager.autonomy
    yield from wait_for(lambda: run.closed)
    assert run.recorder is not None, scene.pjt8_auto_status
    first = json.loads((run.recorder.directory / "summary.json").read_text(encoding="utf-8"))
    assert first["status"] == "complete" and first["steps"] >= 1, first
    # This is a lifecycle check. A newly trained default model can move, whereas
    # the old smoke model stopped; neither can complete a lap in this one second.
    assert first["termination"] in ("stalled", "time_limit") and first["success"] is False, first
    assert run.bridge.process.poll() is not None
    report["model_run"] = dict(first, directory=str(run.recorder.directory), model=run.recorder.context["model"])
    # Cancellation while an inference request is pending must reap the worker.
    scene.pjt8_auto_seconds = 30.
    assert call(bpy.ops.pjt8.autonomous) == {"RUNNING_MODAL"}
    run = manager.autonomy
    yield from wait_for(lambda: run.ready and run.bridge.pending is not None)
    assert call(bpy.ops.pjt8.autonomous) == {"FINISHED"}
    assert run.closed and run.bridge.process.poll() is not None and manager.autonomy is None
    report["cancelled_pending_inference"] = run.recorder.finish()["termination"]
    # A manual position change invalidates a pending image rather than driving
    # from a prediction made at the previous pose.
    assert call(bpy.ops.pjt8.autonomous) == {"RUNNING_MODAL"}
    run = manager.autonomy
    yield from wait_for(lambda: run.ready and run.bridge.pending is not None)
    scene.objects["Jetank_Rig"].location.x += .01
    bpy.context.view_layer.update()
    yield from wait_for(lambda: run.closed)
    assert run.recorder.report["status"] == "error", run.recorder.report
    report["scene_change_rejected"] = True
    # Preview teardown also stops the worker and frees the resources.
    assert call(bpy.ops.pjt8.autonomous) == {"RUNNING_MODAL"}
    run = manager.autonomy
    manager.stop_preview()
    assert run.closed and run.bridge.process.poll() is not None
    assert manager.autonomy is None and manager.offscreen is None and manager.timer is None
    report["preview_shutdown_clean"] = True
    report["status"] = "passed"


iterator = steps()
def tick():
    try:
        return next(iterator)
    except StopIteration:
        pass
    except Exception:
        report.update(status="failed", error=traceback.format_exc())
        manager.shutdown()
    (OUT / "checks.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("AUTONOMOUS_UI_CHECKS", json.dumps(report, ensure_ascii=True), flush=True)
    # Keep this test window for visual inspection. No scene is saved.
    return None

bpy.app.timers.register(tick, first_interval=1.)
