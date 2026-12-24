# SPDX-License-Identifier: GPL-3.0-or-later
"""Persistent EEVEE sensor for the original mat and paired photometric trials (Blender 5.3)."""
import math
import random
import sys
from pathlib import Path

import bpy
import gpu
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "virtual_track"), str(ROOT / "mobilenetv2_tools")]
from camera_effects import inverse_pixels, render_geometry, sensor_response
from geometry import load_config, sample_layout
from jetank_ml.camera import world_camera
from jetank_ml.common import read_json
from jetank_ml.pixel_targets import pixel_route_labels
from renderer import (actual_pose_and_obstacles, build_scene, camera_model, make_bvh,
                      sensor_render_settings, track_mesh, visibility_and_depth)
from road_failure_data import move_camera

SPEC = read_json(ROOT / "mobilenetv2_tools/configs/contract_motion_v6.json")
DARK = {"purple": ([.019,.006,.032], [.060,.017,.081]),
        "charcoal": ([.006,.007,.009], [.038,.040,.044]),
        "navy": ([.006,.011,.029], [.018,.035,.068])}


def create_layout(seed, surface, color="purple", glossy=False):
    config = load_config()
    config["render"]["engine"] = "BLENDER_EEVEE"
    config["track"]["routes"] = ["outer"]
    config["randomization"]["obstacle_count"] = [0, 0]
    layout = sample_layout(config, seed)
    if surface != "printed":
        config["track"]["type"] = "random_cycle"
        config["randomization"]["line_width_range_m"] = [.026,.038]
        dark_layout = sample_layout(config, seed)
        if surface == "dark_reference":
            dark_layout["points"] = layout["points"]
            dark_layout["line_width"] = layout["line_width"]
            dark_layout["extra_branches"] = layout["reference_map"]["branches"]
        layout = dark_layout
        config["appearance"]["environment"] = {"floor": {"kind":"rubber", "colors":DARK[color],
            "scale": 42 + seed % 39, "roughness": .27 if glossy else .91}}
    return config, layout


def optical_settings(seed):
    rng = random.Random(seed)
    angle = rng.uniform(-math.pi, math.pi)
    return dict(seed=seed, direction=[math.cos(angle),math.sin(angle)],
                phase=rng.uniform(0,2*math.pi), period=rng.uniform(.35,.78),
                shadow_dark=rng.uniform(.35,.76), penumbra=rng.uniform(.035,.19),
                hotspot=[rng.uniform(.16,.84),rng.uniform(.26,.84)], radius=rng.uniform(.21,.57),
                glare_gain=rng.uniform(.67,1.25), light_azimuth=rng.uniform(-math.pi,math.pi))


class SceneCamera:
    def __init__(self, config, layout, seed):
        self.config, self.layout = config, layout
        self.frame = dict(layout=layout,pose=dict(x=0.,y=0.,yaw=0.),seed=seed,objects=[])
        self.scene = build_scene(self.frame,config)
        for i, branch in enumerate(layout.get("extra_branches", [])):
            track_mesh(branch, layout["line_width"], bpy.data.materials["Printed black track"], False, "Printed_branch_%d"%i)
        bpy.context.view_layer.update()
        _, self.obstacles = actual_pose_and_obstacles(self.scene)
        self.model = render_geometry(camera_model(config,self.frame),config)
        self.w, self.h = self.model["render_width"],self.model["render_height"]
        gpu.init()
        area=next(a for a in bpy.context.screen.areas if a.type=="VIEW_3D")
        self.view=area.spaces.active
        self.region=next(r for r in area.regions if r.type=="WINDOW")
        self.view.overlay.show_overlays=False
        self.view.shading.type="RENDERED"
        self.view.shading.use_scene_lights_render=True
        self.view.shading.use_scene_world_render=True
        self.scene.eevee.taa_samples=1
        with sensor_render_settings(self.scene,config,self.model):
            self.proj=self.scene.camera.calc_matrix_camera(bpy.context.evaluated_depsgraph_get(),x=self.w,y=self.h)
        self.buffer=gpu.types.GPUOffScreen(self.w,self.h)
        x,y=inverse_pixels(self.model)
        fx=self.model["render_fx"]
        sx=fx*x+self.w/2-.5
        sy=fx*y+self.h/2-.5
        ix,iy=np.floor(sx).astype(int),np.floor(sy).astype(int)
        self.index=(self.h-1-iy)*self.w+ix
        self.dx=(sx-ix)[...,None].astype(np.float32)
        self.dy=(sy-iy)[...,None].astype(np.float32)
        self.rays=np.stack([x,y,np.ones_like(x)],axis=-1)
        self.rays/=np.linalg.norm(self.rays,axis=-1,keepdims=True)
        yy,xx=np.mgrid[:224,:224]
        self.u,self.v=(xx+.5)/224.,(yy+.5)/224.
        self.pose=None

    def close(self):
        self.buffer.free()

    def move(self,pose):
        self.pose=pose
        move_camera(self.scene,pose)

    def render(self):
        cam=self.scene.camera
        self.buffer.draw_view3d(self.scene,bpy.context.view_layer,self.view,self.region,
                                cam.matrix_world.inverted(),self.proj,do_color_management=True)
        with self.buffer.bind():
            buf=gpu.state.active_framebuffer_get().read_color(0,0,self.w,self.h,4,0,"UBYTE")
            buf.dimensions=(self.w*self.h,4)
            data=np.asarray(buf,dtype=np.uint8)
            i,dx,dy=self.index,self.dx,self.dy
            top=data[i,:3]*(1-dx)+data[i+1,:3]*dx
            bot=data[i-self.w,:3]*(1-dx)+data[i-self.w+1,:3]*dx
            return np.rint(top*(1-dy)+bot*dy).clip(0,255).astype(np.uint8)

    def sensor(self, clean, condition, optics, noise_seed):
        image=clean
        if condition != "normal":
            image=clean.astype(np.float32)
            if condition in ("shadow","combined"):
                cam=world_camera({"world_from_camera_blender":list(map(list,self.scene.camera.matrix_world))})
                directions=self.rays @ cam[:3,:3].T
                distance=np.clip((cam[2,3]-.003)/np.maximum(-directions[:,:,2],.001),0,4)
                a,b=optics["direction"]
                phase=(cam[0,3]*a+cam[1,3]*b+distance*(a*directions[:,:,0]+b*directions[:,:,1]))
                stripe=np.sin(phase*(math.tau/optics["period"])+optics["phase"])
                shade=np.clip(.5+stripe/(2*optics["penumbra"]),0,1)
                shade=shade*shade*(3-2*shade)
                image*= (1-optics["shadow_dark"]*shade[...,None]).astype(np.float32)
            if condition in ("glare","combined"):
                angle=self.pose["yaw"]-optics["light_azimuth"]
                cx,cy=optics["hotspot"]
                cx+=.17*math.sin(angle)
                r2=(self.u-cx)**2+(self.v-cy)**2
                halo=np.exp(-r2/(2*optics["radius"]**2))
                core=np.exp(-r2/(.10*optics["radius"]**2))
                veil=np.clip(optics["glare_gain"]*(.07+.53*halo+.60*core),0,1)
                image=image*(1-veil[...,None])*1.12+np.array([255,253,249])*veil[...,None]
            image=np.rint(image).clip(0,255).astype(np.uint8)
        return sensor_response(image,self.config["camera_response"],noise_seed)

    def truth(self):
        tree,classes=make_bvh(self.scene)
        cam=self.scene.camera
        semantic,depth=visibility_and_depth(cam,self.model,tree,classes)
        transform=world_camera({"world_from_camera_blender":list(map(list,cam.matrix_world))})
        points,valid,reasons=pixel_route_labels(self.layout["points"],self.model,transform,depth,semantic,SPEC)
        # Differentiate the selected outer route from other black branches at crossings.
        road=(semantic==1)&(depth>0)
        cloud=(self.rays[road] @ transform[:3,:3].T)*depth[road,None]+transform[:3,3]
        selected=np.zeros(len(cloud),bool)
        path=np.asarray(self.layout["points"])
        tol=(self.layout["line_width"]*.5)**2
        for a,b in zip(path,np.roll(path,-1,axis=0)):
            ab=b-a
            length2=float(ab@ab)
            if length2<1e-16:
                continue
            d=cloud[:,:2]-a
            t=np.clip((d@ab)/length2,0,1)
            selected|=np.sum((d-t[:,None]*ab)**2,axis=1)<=tol
        route=np.zeros(road.shape,bool)
        route[road]=selected & (np.abs(cloud[:,2]-.003)<SPEC["observability"]["depth_tolerance_m"])
        meta=dict(geometric_points=points,geometric_visible=valid,geometric_reasons=reasons,
                  route_pixels=int(route.sum()),world_from_camera=transform.tolist())
        return meta,semantic,depth,route
