# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender integration: snapshot isolation, exact camera pipeline and label geometry.

blender -b --factory-startup --python tests/snapshot_checks.py -- NEW_OUTPUT
"""
import json
import math
import subprocess
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import bpy
import numpy as np
from mathutils import Vector
from camera_effects import render_geometry,inverse_pixels,warp_rgb
from geometry import load_config,sample_layout,sample_frame
from renderer import (build_scene,camera_model,cube,material,actual_pose_and_obstacles,
                      sensor_render_settings,make_bvh,semantic_at_hit,project,read_rgb)
from preview_jobs import scene_state,state_hash

OUT=Path(sys.argv[sys.argv.index('--')+1]).resolve()
OUT.mkdir(parents=True,exist_ok=False)
cfg=load_config();frame=sample_frame(cfg,sample_layout(cfg,71),'on_track',72)
scene=build_scene(frame,cfg)
rig=scene.objects['Jetank_Rig'];rig.location.x+=.037;rig.rotation_euler.z+=.11
obstacle=cube('ManualSnapshotTest',(.1,.2,.055),(.1,.12,.11),material('test',(0.1,.3,.7)),2)
obstacle['collision_spec']=json.dumps({'name':obstacle.name,'shape':'box','length':.1,'width':.12,'height':.11,'collidable':True})
obstacle.location.x=.17;obstacle.rotation_euler.z=.4;obstacle.scale.x*=1.2
bpy.context.view_layer.update()
pose,objects=actual_pose_and_obstacles(scene)
expected_obj=next(o for o in objects if o.get('name')==obstacle.name)
model=render_geometry(camera_model(cfg,frame),cfg)
for density in (.25,.5,1.,2.):
    scaled=render_geometry(camera_model(cfg,frame),cfg,density)
    x,y=inverse_pixels(scaled);sx=x*scaled['render_fx']+scaled['render_width']/2-.5;sy=y*scaled['render_fx']+scaled['render_height']/2-.5
    assert sx.min()>=0 and sx.max()<scaled['render_width']-1
    assert sy.min()>=0 and sy.max()<scaled['render_height']-1
    raw=np.full((scaled['render_height'],scaled['render_width'],3),.5,np.float32)
    assert np.max(abs(warp_rgb(raw,scaled).astype(float)-127.5))<=.5,'All fisheye rays need valid source pixels'

# Deliberately non-default settings must survive even exceptions.
scene.render.resolution_x=321;scene.render.resolution_y=245;scene.render.resolution_percentage=70
scene.render.pixel_aspect_y=1.3;scene.camera.data.shift_x=.12;scene.camera.data.sensor_fit='VERTICAL'
scene.render.filepath='untouched_qa_path';scene.view_settings.exposure=.3
def render_state():
    return (scene.render.engine,scene.render.resolution_x,scene.render.resolution_y,scene.render.resolution_percentage,
            scene.render.pixel_aspect_y,scene.camera.data.lens,scene.camera.data.shift_x,scene.camera.data.sensor_fit,
            scene.view_settings.view_transform,scene.view_settings.exposure,scene.render.filepath)
before=render_state()
try:
    with sensor_render_settings(scene,cfg,model):raise RuntimeError('test exception')
except RuntimeError:pass
assert before==render_state()

snapshot=OUT/'snapshot.blend';frozen=scene_state(scene);sha=state_hash(frozen)
bpy.data.libraries.write(str(snapshot),{scene},path_remap='ABSOLUTE')
# Change live scene AFTER the snapshot: workers must still render the original state.
rig.location.x+=.3;obstacle.location.y+=.2;bpy.context.view_layer.update()
assert state_hash(scene_state(scene))!=sha
results={}
for kind in ('precision','capture'):
    folder=OUT/kind;folder.mkdir()
    job={'kind':kind,'scene_name':scene.name,'state_hash':sha,'jpeg':True,'output':str(OUT/'dataset') if kind=='capture' else None}
    job_path=folder/'job.json';job_path.write_text(json.dumps(job),encoding='utf-8')
    with (folder/'worker.log').open('w') as log:
        code=subprocess.call([bpy.app.binary_path,'-b',str(snapshot),'--python-exit-code','1','--python',str(ROOT/'preview_jobs.py'),'--',str(job_path)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    result=json.loads((folder/'result.json').read_text(encoding='utf-8'))
    assert code==0 and result['status']=='complete',result
    assert result['state_hash']==sha
    assert not list(folder.glob('sensor_*')) and not list(folder.glob('*.jpg'))
    results[kind]=result
    if kind=='precision':assert not (OUT/'dataset').exists(),'Precision must not create a dataset'
assert before==render_state(),'Worker must not alter live render settings'
record=results['capture']['record']
assert all(abs(record['pose_world_m_rad'][k]-pose[k])<1e-6 for k in pose)
actual_obj=next(o for o in record['objects'] if o.get('name')==obstacle.name)
for key in ('x','y','yaw','length','width'):assert abs(expected_obj[key]-actual_obj[key])<1e-6
precision=np.load(OUT/'precision'/'result.npy');saved=np.load(OUT/'capture'/'result.npy')
assert precision.shape==saved.shape==(224,224,3)
assert np.array_equal(precision,saved),'Same snapshot precision JPEG and dataset JPEG must match'

# Independently ray-check saved semantics/depth against the restored frozen scene.
bpy.ops.wm.open_mainfile(filepath=str(snapshot));scene=bpy.context.scene
bvh,classes=make_bvh(scene);sem=(read_rgb(OUT/'dataset'/record['files']['semantic_mask'])[...,0]*255).round().astype(int)
depth=np.load(OUT/'dataset'/record['files']['range_depth'])
x,y=inverse_pixels(model);origin=scene.camera.matrix_world.translation
for u,v in ((0,0),(223,0),(0,223),(223,223),(112,112),(60,160),(160,60)):
    direction=scene.camera.matrix_world.to_3x3()@Vector((float(x[v,u]),-float(y[v,u]),-1));direction.normalize()
    hit,normal,face,distance=bvh.ray_cast(origin,direction,scene.camera.data.clip_end)
    if hit is not None:
        assert sem[v,u]==semantic_at_hit(classes,face,hit)
        assert abs(float(depth[v,u])-distance)<1e-5
        assert np.allclose(project(hit,scene.camera,model),[u+.5,v+.5],atol=.001)
report={'status':'passed','source_ray_bounds_all_densities':True,'render_settings_restored_on_error':True,
        'immutable_snapshot_after_live_movement':True,'manual_obstacle_transform_in_labels':True,
        'precision_no_dataset':True,'precision_jpeg_equals_saved_jpeg':True,'semantic_depth_ray_checks':7,
        'state_hash':sha,'precision_seconds':results['precision']['seconds'],'capture_seconds':results['capture']['seconds']}
(OUT/'checks.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print('PJT8_SNAPSHOT_CHECKS',json.dumps(report),flush=True)
