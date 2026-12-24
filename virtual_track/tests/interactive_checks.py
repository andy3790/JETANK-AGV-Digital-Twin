# SPDX-License-Identifier: GPL-3.0-or-later
"""Explicit UI/GPU QA runner. Not loaded by Open Track.cmd.

Launch a disposable visible Blender with --gpu-backend opengl SCENE --python
panel.py --python tests/interactive_checks.py. Writes QA evidence and one manual
capture, then exits without saving the scene. Scene actions use Blender APIs.
"""
import json
import sys
import time
import traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import bpy
import gpu
import numpy as np
import interactive_preview as live
from renderer import write_png
from preview_jobs import state_hash,scene_state

OUT=ROOT.parents[1]/'.validation'/'pjt8_interactive_final'
OUT.mkdir(parents=True,exist_ok=True)
manager=live.session();window=bpy.context.window
area=next(a for a in window.screen.areas if a.type=='VIEW_3D')
region=next(r for r in area.regions if r.type=='WINDOW')
scene=window.scene
report={'blender':bpy.app.version_string,'gpu':gpu.platform.renderer_get(),'backend':gpu.platform.backend_type_get(),
        'input_method':'Blender API scene actions; physical keyboard holds covered separately, not inferred here'}
def call(method,*args):
    with bpy.context.temp_override(window=window,area=area,region=region):return method(bpy.context,*args)
def clean():
    assert manager.offscreen is None and manager.draw_handle is None and manager.timer is None and manager.driver is None
    assert manager.scratch is None and manager.job is None
    assert manager._depsgraph not in bpy.app.handlers.depsgraph_update_post
    assert manager._load not in bpy.app.handlers.load_pre
def baseline():
    return {'engine':scene.render.engine,'size':[scene.render.resolution_x,scene.render.resolution_y],
            'lens':scene.camera.data.lens,'sensor_fit':scene.camera.data.sensor_fit,'view':scene.view_settings.view_transform,
            'filepath':scene.render.filepath,'shading':area.spaces.active.shading.type,'overlay':area.spaces.active.overlay.show_overlays}
def wait_for(predicate,timeout=90):
    started=time.perf_counter()
    while not predicate():
        assert time.perf_counter()-started<timeout,('Timed out',scene.pjt8_preview_status,scene.pjt8_job_status)
        yield .1
def steps():
    before=baseline();initial_files=set((ROOT/'datasets').glob('*'))
    call(manager.start_preview);handle=manager.draw_handle;timer=manager.timer
    call(manager.start_preview)
    assert manager.draw_handle==handle and manager.timer==timer
    yield from wait_for(lambda:len(manager.frames)>=50)
    report['idle_metrics']=dict(manager.metrics)
    write_png(OUT/'fast_before.png',manager.live_rgb)
    original=manager.live_rgb.copy();rig=scene.objects['Jetank_Rig'];original_pose=rig.matrix_world.copy()
    rig.rotation_euler.z+=.22;rig.location.x+=.012;bpy.context.view_layer.update()
    yield from wait_for(lambda:manager.live_rgb is not None and float(np.abs(manager.live_rgb.astype(float)-original.astype(float)).mean())>1.)
    report['movement_metrics']=dict(manager.metrics)
    write_png(OUT/'fast_after.png',manager.live_rgb)
    assert scene.camera.parent==rig
    assert set((ROOT/'datasets').glob('*'))==initial_files,'Preview must not write datasets'
    scene.pjt8_preview_jpeg=False
    yield from wait_for(lambda:'OFF' in manager.jpeg_status)
    report['jpeg_off_label']=manager.jpeg_status
    scene.pjt8_preview_jpeg=True
    yield from wait_for(lambda:'ON' in manager.jpeg_status)
    call(manager.queue_job,'precision')
    yield from wait_for(lambda:manager.job is not None or (manager.last_result and manager.last_result.get('status')=='error'))
    assert manager.job is not None,manager.last_result
    frozen_hash=manager.job['state_hash'];rig.rotation_euler.z-=.17;bpy.context.view_layer.update()
    assert frozen_hash!=state_hash(scene_state(scene))
    yield from wait_for(lambda:manager.job is None)
    assert manager.last_result['status']=='complete',manager.last_result
    assert manager.last_result['state_hash']==frozen_hash
    report['precision']=manager.last_result
    write_png(OUT/'paired_fast.png',manager.paired_fast);write_png(OUT/'paired_cycles.png',manager.precision_rgb)
    assert set((ROOT/'datasets').glob('*'))==initial_files,'Precision must not write datasets'
    scene.pjt8_compare=False
    call(manager.queue_job,'capture')
    yield from wait_for(lambda:manager.job is not None)
    frozen_hash=manager.job['state_hash'];output=manager.job['output']
    manager.stop_preview()  # Accepted save continues; HUD/drive resources stop now.
    assert manager.offscreen is None and manager.draw_handle is None and manager.scratch is None
    rig.location.x+=.1;bpy.context.view_layer.update()
    yield from wait_for(lambda:manager.job is None and manager.timer is None)
    assert manager.last_result['status']=='complete',manager.last_result
    assert manager.last_result['state_hash']==frozen_hash
    clean();report['capture_after_preview_stop']={'output':output,'snapshot':frozen_hash,'wall_seconds':manager.last_result['wall_seconds']}
    # Three complete preview lifecycles; no duplicate timer/handler/GPU allocation.
    for i in range(3):
        call(manager.start_preview)
        yield from wait_for(lambda:len(manager.frames)>=4)
        assert manager.offscreen is not None
        manager.stop_preview();clean()
    # Cancel an in-flight precision check; no orphan worker or scratch directory.
    call(manager.start_preview);call(manager.queue_job,'precision')
    yield from wait_for(lambda:manager.job is not None)
    proc=manager.job['process'];path=manager.job['folder'];manager.stop_preview()
    assert proc.poll() is not None and not path.exists();clean()
    rig.matrix_world=original_pose;bpy.context.view_layer.update()
    assert before==baseline(),(before,baseline())
    report.update(status='passed',three_preview_cycles_clean=True,duplicate_start_idempotent=True,
                  precision_cancel_worker_and_temp_clean=True,preview_and_precision_no_dataset=True,
                  render_camera_view_settings_restored=True,original_render=before)

iterator=steps()
def run():
    try:return next(iterator)
    except StopIteration:pass
    except Exception:
        report.update(status='failed',error=traceback.format_exc())
        manager.shutdown()
    (OUT/'checks.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print('PJT8_INTERACTIVE_CHECKS',json.dumps(report,ensure_ascii=False),flush=True)
    bpy.ops.wm.quit_blender()
    return None
bpy.app.timers.register(run,first_interval=3.)
