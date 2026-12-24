# SPDX-License-Identifier: GPL-3.0-or-later
"""Read-only QA observer for an explicitly launched Blender test window.

Not loaded by Open Track.cmd. Writes bounded diagnostic images, not dataset frames.
"""
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import bpy
import interactive_preview as live
from renderer import write_png

OUT=ROOT.parents[1]/'.validation'/'pjt8_interactive'
OUT.mkdir(parents=True,exist_ok=True)
saved_result=None
saved_first=False
initial_pose=None
saved_move=False


def observe():
    global saved_result,saved_first,initial_pose,saved_move
    try:
        manager=live.session();scene=bpy.context.scene
        rig=scene.objects.get('Jetank_Rig')
        state={'preview':manager.preview,'driver':manager.driver is not None,'pending':manager.pending_job,
               'job':{k:v for k,v in manager.job.items() if k in ('kind','output','state_hash','fast_source_scale')} if manager.job else None,
               'pose':[float(rig.location.x),float(rig.location.y),float(rig.rotation_euler.z)] if rig else None,
               'metrics':manager.metrics,'preview_status':scene.pjt8_preview_status,'job_status':scene.pjt8_job_status,
               'drive_status':scene.pjt8_drive_status,'last_result':manager.last_result,
               'resources':{'draw_handler':manager.draw_handle is not None,'app_timer':manager.timer is not None,
                            'gpu_offscreen':manager.offscreen is not None,'depsgraph_handler':manager._depsgraph in bpy.app.handlers.depsgraph_update_post,
                            'load_handler':manager._load in bpy.app.handlers.load_pre,'scratch_dirs':[p.name for p in live.SCRATCH.iterdir()] if live.SCRATCH.exists() else []},
               'render':{'engine':scene.render.engine,'size':[scene.render.resolution_x,scene.render.resolution_y],
                         'lens':scene.camera.data.lens,'view':scene.view_settings.view_transform,'file':scene.render.filepath}}
        if manager.driver:
            state['keys']=sorted(manager.driver.input.keys);state['discarded_time_s']=manager.driver.input.discarded_time_s
        (OUT/'state.json').write_text(json.dumps(state,ensure_ascii=False,indent=2),encoding='utf-8')
        if manager.live_rgb is not None and not saved_first:
            write_png(OUT/'fast_initial.png',manager.live_rgb);saved_first=True;initial_pose=state['pose']
        if initial_pose and not saved_move and state['pose'] and sum(abs(a-b) for a,b in zip(initial_pose,state['pose']))>.03 and manager.live_rgb is not None:
            write_png(OUT/'fast_moved.png',manager.live_rgb);saved_move=True
        result=manager.last_result
        if result and result.get('status')=='complete' and result.get('state_hash')!=saved_result:
            saved_result=result['state_hash']
            write_png(OUT/'paired_fast.png',manager.paired_fast)
            write_png(OUT/'paired_cycles.png',manager.precision_rgb)
            (OUT/'comparison.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    except Exception as exc:print('PJT8_QA_OBSERVER',repr(exc),flush=True)
    return 1.0

bpy.app.timers.register(observe,first_interval=2.)
