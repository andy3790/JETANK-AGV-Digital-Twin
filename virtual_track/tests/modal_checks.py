# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender operator tests with synthetic events, not physical OS-held keys."""
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import bpy
from geometry import load_config,sample_layout,sample_frame
from renderer import build_scene
import panel
import interactive_preview as live

overlap=SimpleNamespace(regions=[SimpleNamespace(type='WINDOW',x=0,y=0,width=1000,height=800),
                                SimpleNamespace(type='UI',x=750,y=0,width=250,height=800)])
assert live.inside_viewport(overlap,300,400)
assert not live.inside_viewport(overlap,800,400)

cfg=load_config();build_scene(sample_frame(cfg,sample_layout(cfg,71),'on_track',72),cfg)
scene=bpy.context.scene;scene.pjt8_drive_collision=False
window=bpy.context.window;area=next(a for a in window.screen.areas if a.type=='VIEW_3D');region=next(r for r in area.regions if r.type=='WINDOW')
clock=[100.]
def event(kind,value='PRESS',**kw):
    return SimpleNamespace(type=kind,value=value,mouse_x=region.x+100,mouse_y=region.y+100,is_repeat=False,**kw)

with bpy.context.temp_override(window=window,area=area,region=region),patch.object(live,'foreground_this_process',return_value=True),patch.object(live.time,'perf_counter',side_effect=lambda:clock[0]):
    assert bpy.ops.pjt8.keyboard_drive()=={'RUNNING_MODAL'}
    manager=live.session();op=manager.driver;rig=scene.objects['Jetank_Rig'];origin=rig.matrix_world.copy();camera_local=scene.camera.matrix_local.copy()
    def send(kind,value='PRESS'):
        return op.modal(bpy.context,event(kind,value))
    def tick(count=30,dt=.02):
        for _ in range(count):clock[0]+=dt;send('TIMER','NOTHING')
    def reset():manager.reset_home(bpy.context);op.input.clear();tick(1)
    traces={}
    for keys in (('W',),('S',),('A',),('D',),('W','A'),('W','D'),('UP_ARROW',),('DOWN_ARROW',),('LEFT_ARROW',),('RIGHT_ARROW',),('W','LEFT_SHIFT')):
        reset();before=rig.matrix_world.copy()
        for key in keys:send(key)
        tick();traces['+'.join(keys)]=[float(v) for v in rig.location]+[float(rig.rotation_euler.z)]
        assert (rig.matrix_world.translation-before.translation).length>0 or abs(rig.rotation_euler.z-before.to_euler().z)>.001
        for key in keys:send(key,'RELEASE')
        stopped=rig.matrix_world.copy();tick()
        assert rig.matrix_world==stopped,'Released keys must stop motion'
    reset();send('W');tick();send('SPACE');stopped=rig.matrix_world.copy();tick()
    assert stopped==rig.matrix_world and not op.input.keys and op.input.velocities==(0.,0.)
    send('W');tick();assert stopped==rig.matrix_world,'Held repeat after Space must remain blocked'
    send('W','RELEASE');send('W');tick();assert rig.matrix_world!=stopped
    with patch.object(live,'foreground_this_process',return_value=False):
        send('TIMER','NOTHING')
    assert not op.input.keys and op.input.velocities==(0.,0.)
    stopped=rig.matrix_world.copy();tick();assert stopped==rig.matrix_world
    repeat=event('W');repeat.is_repeat=True;op.modal(bpy.context,repeat)
    assert not op.input.keys,'Focus regain must not auto-resume OS key repeat'
    send('W');tick();send('WINDOW_DEACTIVATE');assert not op.input.keys
    reset();send('W');tick();before=rig.location.copy();tick(1,dt=5.)
    assert (rig.location-before).length<=scene.pjt8_drive_speed*.05+1e-6
    assert scene.camera.parent==rig
    assert max(abs(a-b) for row_a,row_b in zip(scene.camera.matrix_local,camera_local) for a,b in zip(row_a,row_b))<1e-6
    expected_camera=rig.matrix_world@camera_local
    assert max(abs(a-b) for row_a,row_b in zip(scene.camera.matrix_world,expected_camera) for a,b in zip(row_a,row_b))<1e-6
    reset();assert (rig.matrix_world.translation-origin.translation).length<1e-6
    assert send('ESC')=={'CANCELLED'} and manager.driver is None and op.event_timer is None
    # Outside drive mode no keymaps/OS hooks were installed. Repeated registration
    # and start/stop must not retain this session's handlers or drive timers.
    for _ in range(3):
        bpy.ops.pjt8.keyboard_drive();driver=manager.driver;manager.stop_preview()
        assert manager.driver is None and driver.event_timer is None
        assert manager._depsgraph not in bpy.app.handlers.depsgraph_update_post
        assert manager._load not in bpy.app.handlers.load_pre
    manager.shutdown()
report={'status':'passed','event_source':'synthetic events through real Blender modal operator',
        'motion_cases':traces,'release_space_focus_delay_home_camera_parent':True,'three_drive_cycles_cleanup':True,
        'physical_os_hold_and_alt_tab':'not covered by this test'}
out=ROOT.parents[1]/'.validation'/'pjt8_modal_checks.json'
out.write_text(json.dumps(report,indent=2),encoding='utf-8')
print('PJT8_MODAL_CHECKS',json.dumps(report),flush=True)
