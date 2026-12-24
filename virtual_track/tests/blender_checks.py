# SPDX-License-Identifier: GPL-3.0-or-later
"""Independent projection, occlusion and sidebar checks; run inside Blender."""
import sys
import math
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import bpy
import numpy as np
from mathutils import Vector
from geometry import load_config, sample_layout, sample_frame, initial_pose_clear
from renderer import build_scene, camera_model, inverse_pixels, project, make_bvh, cube, material, semantic_at_hit

cfg = load_config()
frame = sample_frame(cfg,sample_layout(cfg,71),"on_track",72)
frame["objects"] = []
scene = build_scene(frame,cfg)
model = camera_model(cfg,frame)
from camera_effects import inverse_coordinates,clear_projection_cache
for distortion in ((0.,0.,0.,0.),(.02,-.002,.0001,0.)):
    calibrated=dict(model,distortion=distortion)
    u,v=np.meshgrid(np.arange(model['width'])+.5,np.arange(model['height'])+.5)
    direct=inverse_coordinates(u,v,calibrated);cached=inverse_pixels(calibrated)
    assert all(np.array_equal(a,b) for a,b in zip(direct,cached))
    clear_projection_cache()
    assert all(np.array_equal(a,b) for a,b in zip(direct,inverse_pixels(calibrated)))
camera = scene.camera
x,y = inverse_pixels(model)
for u,v in ((20,20),(112,112),(190,190),(20,190)):
    point = camera.matrix_world @ Vector((float(x[v,u])*2,-float(y[v,u])*2,-2))
    projected = project(point,camera,model)
    assert np.allclose(projected,[u+0.5,v+0.5],atol=1e-3),(projected,u,v)

# A known point on the track must become occluded when a physical cube is placed on its ray.
points = frame["layout"]["points"]
candidates = []
for p in points:
    xyz = Vector((p[0],p[1],0.003))
    uv = project(xyz,camera,model)
    if uv and 25 < uv[0] < model["width"]-25 and 25 < uv[1] < model["height"]-25:
        candidates.append(xyz)
assert candidates,"No visible test point"
point = min(candidates,key=lambda p:(p-camera.matrix_world.translation).length)
origin = camera.matrix_world.translation
delta = point-origin
bvh,classes = make_bvh(scene)
hit,normal,face,distance = bvh.ray_cast(origin,delta.normalized(),delta.length+0.02)
assert hit is not None and semantic_at_hit(classes,face,hit) == 1
middle = origin+delta*0.65
blocker = cube("OcclusionTest",middle,(0.09,0.09,0.09),material("Occluder",(0,0,0)),2)
bpy.context.view_layer.update()
bvh,classes = make_bvh(scene)
hit,normal,face,distance = bvh.ray_cast(origin,delta.normalized(),delta.length+0.02)
assert hit is not None and semantic_at_hit(classes,face,hit) == 2,"Foreground obstacle must occlude track"
blocker.hide_render = True
bvh,classes = make_bvh(scene)
hit,normal,face,distance = bvh.ray_cast(origin,delta.normalized(),delta.length+0.02)
assert hit is not None and semantic_at_hit(classes,face,hit) == 1,"Hidden geometry must not appear in labels"

if cfg.get('appearance',{}).get('mode')=='photo_textured':
    # Query real mat UV coordinates through the ray BVH, including bright ink
    # folds and a coloured printed block. No mesh-constant class is sufficient.
    from analyze_reference import read_image
    tex=read_image(ROOT/cfg['appearance']['mat_semantic'])[...,0]
    side=cfg['track']['map_side_m']
    for semantic in (0,1,3):
        ys,xs=np.where(tex==semantic)
        for k in np.linspace(0,len(xs)-1,7).astype(int):
            xx=((xs[k]+.5)/tex.shape[1]-.5)*side
            yy=(.5-(ys[k]+.5)/tex.shape[0])*side
            hit,normal,face,distance=bvh.ray_cast(Vector((xx,yy,.0035)),Vector((0,0,-1)),.001)
            assert hit is not None and semantic_at_hit(classes,face,hit)==semantic,(semantic,xx,yy)

from collect import prepare_sample
from renderer import actual_pose_and_obstacles
for index in (5,37,45):
    layout=sample_layout(cfg,(42*1000003+(index//8)*7919)%2147483647)
    seed=(42*100003+index*15331)%2147483647
    accepted=prepare_sample(cfg,layout,'lost',seed)
    pose,obstacles=actual_pose_and_obstacles(bpy.context.scene)
    assert initial_pose_clear(pose,obstacles,cfg)
    assert accepted['sampling_attempts']>1
    repeated=prepare_sample(cfg,layout,'lost',seed)
    assert accepted==repeated,'Room-aware retries must be deterministic'

import panel
assert hasattr(bpy.types.Scene,"pjt8_seed")
assert bpy.ops.pjt8.move(direction="LEFT") == {"FINISHED"}
assert bpy.ops.pjt8.sample() == {"FINISHED"}
assert bpy.ops.pjt8.drive() == {"FINISHED"}
print('PJT8_BLENDER_CHECKS passed: lens roundtrip, foreground occlusion, hidden geometry, sidebar registration, move, scene sampling and skid-steer preview')
