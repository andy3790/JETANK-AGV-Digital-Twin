# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender scene, matched lens projection, occlusion-aware labels and PNG output."""
from __future__ import annotations

import json
import math
import struct
import zlib
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from cycles_runtime import runtime
from geometry import nearest_path, advance_path, route_targets, swept_actions, wrap
from camera_effects import model_from_config, inverse_pixels, project_xy, sensor_response, write_jpeg, bilinear, render_geometry, process_camera_rgb, warp_rgb
from photo_scene import create_surfaces,configure_lighting,room_detail

SEMANTICS = {0: "background_floor", 1: "track_line", 2: "obstacle", 3: "visual_distractor", 4: "robot", 5: "boundary"}


def write_png(path, pixels):
    pixels = np.ascontiguousarray(pixels, dtype=np.uint8)
    h, w = pixels.shape[:2]
    channels = 1 if pixels.ndim == 2 else pixels.shape[2]
    if channels not in (1, 3):
        raise ValueError("PNG writer accepts grey or RGB uint8 arrays.")
    def chunk(kind, data):
        return struct.pack(">I",len(data))+kind+data+struct.pack(">I",zlib.crc32(kind+data)&0xffffffff)
    rows = pixels.reshape(h,w*channels)
    raw = b"".join(b"\0"+row.tobytes() for row in rows)
    payload = b"\x89PNG\r\n\x1a\n"+chunk(b"IHDR",struct.pack(">IIBBBBB",w,h,8,0 if channels==1 else 2,0,0,0))
    if channels == 3:
        payload += chunk(b"sRGB",b"\0")
    Path(path).write_bytes(payload+chunk(b"IDAT",zlib.compress(raw,6))+chunk(b"IEND",b""))


def read_rgb(path):
    image = bpy.data.images.load(str(Path(path).resolve()), check_existing=False)
    image.colorspace_settings.name = "Non-Color"
    w,h = image.size
    pixels = np.empty(w*h*4,dtype=np.float32)
    image.pixels.foreach_get(pixels)
    result = pixels.reshape(h,w,4)[::-1,:,:3].copy()
    bpy.data.images.remove(image)
    return result


def png_to_jpeg(src, dest):
    image = bpy.data.images.load(str(Path(src).resolve()), check_existing=False)
    # Blender loads file images lazily: read the pixels before replacing its source path.
    _ = image.pixels[0]
    image.filepath_raw = str(Path(dest).resolve())
    image.file_format = "JPEG"
    image.save()
    bpy.data.images.remove(image)


def material(name, color, roughness=0.7, noise=False):
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (*color,1)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    bsdf = next(n for n in nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Base Color"].default_value = (*color,1)
    bsdf.inputs["Roughness"].default_value = roughness
    if noise:
        texture = nodes.new("ShaderNodeTexNoise")
        texture.inputs["Scale"].default_value = 7.0
        texture.inputs["Detail"].default_value = 2.0
        ramp = nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].color = (*[c*0.86 for c in color],1)
        ramp.color_ramp.elements[1].color = (*color,1)
        mat.node_tree.links.new(texture.outputs["Fac"],ramp.inputs["Fac"])
        mat.node_tree.links.new(ramp.outputs["Color"],bsdf.inputs["Base Color"])
    return mat


def tag(obj, semantic, mat=None):
    obj["semantic_id"] = semantic
    if mat:
        obj.data.materials.append(mat)
        obj.color = mat.diffuse_color
    return obj


def cube(name, location, dimensions, mat, semantic=0, yaw=0):
    bpy.ops.mesh.primitive_cube_add(size=1,location=location)
    obj = bpy.context.object
    obj.name = name
    obj.dimensions = dimensions
    obj.rotation_euler.z = yaw
    tag(obj,semantic,mat)
    return obj


def polygon(name, points, z, mat, semantic=3):
    mesh = bpy.data.meshes.new(name+"_mesh")
    mesh.from_pydata([(p[0],p[1],z) for p in points],[],[tuple(range(len(points)))])
    mesh.update()
    obj = bpy.data.objects.new(name,mesh)
    bpy.context.collection.objects.link(obj)
    return tag(obj,semantic,mat)


def track_mesh(points, width, mat, closed=True, name="Track_Line"):
    vertices, faces = [], []
    for i,p in enumerate(points):
        a = points[(i-1)%len(points)] if closed or i>0 else points[0]
        b = points[(i+1)%len(points)] if closed or i<len(points)-1 else points[-1]
        dx,dy = b[0]-a[0],b[1]-a[1]
        norm = math.hypot(dx,dy)
        nx,ny = -dy/norm,dx/norm
        vertices.extend([(p[0]+nx*width/2,p[1]+ny*width/2,0.003),(p[0]-nx*width/2,p[1]-ny*width/2,0.003)])
        j = (i+1)%len(points)
        if closed or i<len(points)-1:
            faces.append((2*i,2*i+1,2*j+1,2*j))
    mesh = bpy.data.meshes.new("TrackRibbonGeometry")
    mesh.from_pydata(vertices,[],faces)
    mesh.update()
    obj = bpy.data.objects.new(name,mesh)
    bpy.context.collection.objects.link(obj)
    return tag(obj,1,mat)


def build_scene(frame, config):
    scene = bpy.context.scene
    # The script is launched in a factory scene or our own generated .blend.
    # Remove scene objects, not files or user assets on disk.
    for obj in list(scene.objects):
        bpy.data.objects.remove(obj,do_unlink=True)
    for collection in (bpy.data.meshes,bpy.data.materials,bpy.data.cameras,bpy.data.lights):
        for block in list(collection):
            if block.users == 0:
                collection.remove(block)
    layout = frame["layout"]
    scene.render.engine = config["render"]["engine"]
    if scene.render.engine == "CYCLES":
        runtime.apply(scene)
        scene.cycles.samples = config["render"]["samples"]
        scene.cycles.use_denoising = config["render"]["denoise"]
        scene.cycles.seed = frame["seed"] % 2147483647
        scene.cycles.max_bounces = 4
    scene.render.threads_mode = "FIXED"
    scene.render.threads = config["render"]["threads"]
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"
    scene.render.resolution_percentage = 100
    scene.render.pixel_aspect_x = scene.render.pixel_aspect_y = 1
    scene.render.film_transparent = False
    # Photo albedo is already display-referred. AgX would apply a second strong
    # highlight desaturation; the fixed camera response below supplies the ISP tone.
    scene.view_settings.view_transform = config.get('appearance',{}).get('view_transform','AgX')
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0
    scene.view_settings.gamma = 1
    scene.unit_settings.system = "METRIC"
    scene.world = bpy.data.worlds.get("PJT8_World") or bpy.data.worlds.new("PJT8_World")
    scene.world.use_nodes = True
    scene.world.node_tree.nodes.get("Background").inputs[0].default_value = (0.68,0.73,0.82,1)
    scene.world.node_tree.nodes.get("Background").inputs[1].default_value = 0.30

    dedicated = bool(frame.get("course"))
    photo_surfaces = False if dedicated else create_surfaces(config,cube)
    if not photo_surfaces:
        floor = material("Grey carpet",(.16,.17,.18),noise=True)
        cube("Floor",(0,0,-0.04),(10,10,0.08),floor)
    tape = material("Printed black track",(0.012,0.013,0.016),0.85)
    reference = layout.get("reference_map")
    if dedicated:
        from course import draw_surface
        draw_surface(frame, cube, material, track_mesh, tape)
    elif reference and not photo_surfaces:
        side = reference["map_side_m"]
        paper = material("White printed square mat",layout["floor_color"],noise=True)
        cube("Square_Mat",(0,0,.0005),(side,side,.001),paper)
        track_mesh(reference["outer_points"],layout["line_width"],tape)
        for i,points in enumerate(reference["branches"]):
            track_mesh(points,layout["line_width"],tape,False,"Track_Branch_%d"%i)
        for marker in reference["markers"]:
            polygon("Marker_"+marker["name"],marker["corners"],.0012,material(marker["name"],marker["color"]))
        for text,size,y in (("SSAFY",side*.033,0.012),("IoT Data",side*.012,-.014)):
            bpy.ops.object.text_add(location=(0,y,.0014))
            obj=bpy.context.object; obj.name="Printed_"+text
            obj.data.body=text;obj.data.size=size;obj.data.align_x='CENTER'
            obj.data.extrude=0;obj.data.materials.append(material("Logo ink",(.10,.20,.35)))
            bpy.ops.object.convert(target='MESH')
            tag(bpy.context.object,3)
    elif not reference:
        track_mesh(layout["points"],layout["line_width"],tape)
    wallmat = material("Room boundaries",(0.62,0.65,0.68))
    for name,x,y,l,w in (("north",0,4.6,9.2,0.08),("south",0,-4.6,9.2,0.08),("east",4.6,0,0.08,9.2),("west",-4.6,0,0.08,9.2)):
        obj = cube("Boundary_"+name,(x,y,0.6),(l,w,1.2),wallmat,5)
        obj["collision_spec"] = json.dumps({"name":obj.name,"shape":"box","length":l,"width":w,"height":1.2,"collidable":True})
    if not dedicated:
        # Reference photographs contain green/orange floor markings. They are distractors, not track.
        for i,(x,y,color) in enumerate(() if reference else ((-1.0,0.5,(0.08,0.36,0.21)),(0.7,-0.4,(0.67,0.29,0.045)),(0.9,1.7,(0.09,0.39,0.27)),(-1.9,-0.9,(0.55,0.25,0.04)))):
            cube("FloorMarker_%d"%i,(x,y,0.001),(0.34,0.22,0.002),material("Marker%d"%i,color),3,yaw=0.25*i)
        # Coarse room context, visibly similar to the photographed indoor testing area.
        metal = material("Desk legs",(0.10,0.11,0.12))
        for x in (-1.5,1.5):
            for y in (-1.1,0.0,1.1):
                leg = cube("RoomLeg",(x,y,0.38),(0.055,0.055,0.76),metal,2)
                leg["collision_spec"] = json.dumps({"name":leg.name,"shape":"box","length":0.055,"width":0.055,"height":0.76,"collidable":True})
        for x in (-1.5,1.5):
            cube("RoomDesk",(x,0,0.77),(0.65,2.5,0.045),material("DeskTop",(0.63,0.60,0.56)))
        case_mat=material("Black equipment cases",(.035,.038,.042),.50)
        for x,y,length in ((-.65,1.05,.42),(.4,1.05,.50),(.9,-.7,.38)):
            case=cube("EquipmentCase",(x,y,.25),(length,.16,.50),case_mat,2)
            case["collision_spec"]=json.dumps({"shape":"box","length":length,"width":.16,"height":.50,"collidable":True})
        room_detail(config,cube,material)

    for spec in frame["objects"]:
        mat = material(spec["name"]+"_material",spec["color"],0.55)
        sem = 2 if spec.get("collidable",True) else 3
        if spec["shape"] == "sphere":
            bpy.ops.mesh.primitive_uv_sphere_add(segments=24,ring_count=12,radius=spec["radius"],location=(spec["x"],spec["y"],spec["radius"]))
            obj = tag(bpy.context.object,sem,mat)
        elif spec["shape"] == "cylinder":
            bpy.ops.mesh.primitive_cylinder_add(vertices=32,radius=spec["radius"],depth=spec["height"],location=(spec["x"],spec["y"],spec["height"]/2))
            obj = tag(bpy.context.object,sem,mat)
        else:
            obj = cube(spec["name"],(spec["x"],spec["y"],spec["height"]/2),(spec["length"],spec["width"],spec["height"]),mat,sem,spec["yaw"])
        obj.name = spec["name"]
        obj["collision_spec"] = json.dumps(spec)

    pose, robot = frame["pose"],config["robot"]
    rig = bpy.data.objects.new("Jetank_Rig",None)
    bpy.context.collection.objects.link(rig)
    rig.empty_display_type = "ARROWS"
    rig.empty_display_size = 0.24
    bodymat=material("JETANK black aluminium",(.025,.03,.034),.45)
    chassis = cube("Jetank_Body",(0,0,robot["height_m"]/2),(robot["length_m"],robot["width_m"]*0.65,robot["height_m"]),bodymat,4)
    chassis.parent = rig
    rubber = material("Jetank rubber",(0.025,0.027,0.029))
    for side in (-1,1):
        tw=robot.get('track_width_m',robot['width_m']*.20)
        obj = cube("Jetank_Tread",(0,side*(robot["width_m"]-tw)/2,0.04),(robot["length_m"],tw,0.08),rubber,4)
        obj.parent = rig
        for i in range(13):
            tread=cube('Tread_grip',(-robot['length_m']/2+(i+.5)*robot['length_m']/13,side*(robot['width_m']-tw)/2,.082),(robot['length_m']/22,tw,.007),rubber,4)
            tread.parent=rig
    board=cube('Jetson_Nano_Board',(-.04,0,.117),(.10,.08,.012),material('PCB',(.035,.18,.10)),4);board.parent=rig
    heatsink=cube('Heatsink',(-.04,0,.135),(.04,.04,.022),bodymat,4);heatsink.parent=rig
    camera_config = layout["camera"]
    # Stock arm silhouette, using 90/160 mm link constants from Waveshare's control source.
    # The mounted pose is estimated; it is intentionally kept behind the optical centre.
    a=Vector((-.02,0,.13)); tip=Vector((camera_config['forward_offset_m']-.025,0,camera_config['height_m']-.012))
    # Exact two-link lengths when the estimated mounting pose is reachable.
    l1,l2=robot.get('arm_link_lengths_m',[.09,.16]); delta=tip-a; d=delta.length
    along=max(-l1,min(l1,(l1*l1-l2*l2+d*d)/(2*max(d,1e-8))))
    perpendicular=Vector((-delta.z,0,delta.x)).normalized()
    elbow=a+delta.normalized()*along+perpendicular*math.sqrt(max(0,l1*l1-along*along))
    joints=[a,elbow,tip]
    for a,b in zip(joints,joints[1:]):
        link=cube('JETANK_Arm_Link',(a+b)/2,(.026,.04,(b-a).length),bodymat,4)
        link.rotation_euler=(b-a).to_track_quat('Z','Y').to_euler();link.parent=rig
    camera_data = bpy.data.cameras.new("JetankCamera")
    camera = bpy.data.objects.new("Jetank_Camera",camera_data)
    bpy.context.collection.objects.link(camera)
    camera.parent = rig
    camera.location = (camera_config["forward_offset_m"],camera_config["lateral_offset_m"],camera_config["height_m"])
    pitch = math.radians(camera_config["pitch_down_deg"])
    camera.rotation_euler = Vector((math.cos(pitch),0,-math.sin(pitch))).to_track_quat("-Z","Y").to_euler()
    camera_data.type = "PERSP"
    camera_data.sensor_fit = "HORIZONTAL"
    camera_data.sensor_width = 36
    camera_data.clip_start = 0.01
    camera_data.clip_end = 30
    camera_data.dof.use_dof = False
    camera_data.lens = 36/(2*math.tan(math.radians(camera_config["horizontal_fov_deg"])/2))
    rig.location = (pose["x"],pose["y"],0)
    rig.rotation_euler.z = pose["yaw"]
    scene.camera = camera
    scene.render.resolution_x = config["image"]["width"]
    scene.render.resolution_y = config["image"]["height"]

    bpy.ops.object.light_add(type="AREA",location=(-1,-0.5,3.4))
    bpy.context.object.name = "Ceiling_Light"
    bpy.context.object.data.energy = layout["light_energy"]
    bpy.context.object.data.shape = "DISK"
    bpy.context.object.data.size = 4.5
    bpy.ops.object.light_add(type="SUN",location=(0,0,3))
    bpy.context.object.name = "Window_Light"
    bpy.context.object.rotation_euler = layout["sun_rotation"]
    bpy.context.object.data.energy = layout["sun_energy"]
    bpy.context.object.data.angle = math.radians(8)
    configure_lighting(scene,frame,config)
    scene["pjt8_config_json"] = json.dumps(config)
    scene["pjt8_frame_json"] = json.dumps(frame)
    bpy.context.view_layer.update()
    bpy.ops.object.select_all(action="DESELECT")
    rig.select_set(True)
    bpy.context.view_layer.objects.active = rig
    return scene


def camera_model(config, frame):
    return model_from_config(config,frame["layout"]["camera"])


def project(point, camera, model):
    p = camera.matrix_world.inverted() @ Vector(point)
    depth = -p.z
    if depth <= camera.data.clip_start:
        return None
    x,y = p.x/depth,-p.y/depth
    return project_xy(x,y,model)


def make_bvh(scene):
    vertices, triangles, classes = [],[],[]
    depsgraph = bpy.context.evaluated_depsgraph_get()
    for obj in scene.objects:
        if obj.type != "MESH" or obj.hide_render:
            continue
        evaluated = obj.evaluated_get(depsgraph)
        mesh = evaluated.to_mesh()
        mesh.calc_loop_triangles()
        offset = len(vertices)
        vertices.extend([evaluated.matrix_world @ v.co for v in mesh.vertices])
        triangles.extend([tuple(offset+i for i in face.vertices) for face in mesh.loop_triangles])
        semantic=int(obj.get('semantic_id',0))
        if 'semantic_texture' in obj:
            texture_path=Path(obj['semantic_texture'])
            if not texture_path.is_absolute():texture_path=Path(__file__).resolve().parent/texture_path
            texture=np.round(read_rgb(texture_path)[...,0]*255).astype(np.uint8)
            semantic={'texture':texture,'local_from_world':obj.matrix_world.inverted().copy(),'side':float(obj['surface_side_m'])}
        classes.extend([semantic]*len(mesh.loop_triangles))
        evaluated.to_mesh_clear()
    return BVHTree.FromPolygons(vertices,triangles,all_triangles=True),classes


def semantic_at_hit(classes,face,hit):
    entry=classes[face]
    if isinstance(entry,int):return entry
    p=entry['local_from_world']@hit;side=entry['side'];texture=entry['texture'];h,w=texture.shape
    x=max(0,min(w-1,int((p.x/side+.5)*w)))
    y=max(0,min(h-1,int((.5-p.y/side)*h)))
    return int(texture[y,x])


def visibility_and_depth(camera, model, bvh, classes):
    x,y = inverse_pixels(model)
    local = np.stack([x,-y,-np.ones_like(x)],axis=-1)
    rotation = np.asarray(camera.matrix_world.to_3x3(),dtype=np.float64)
    rays = local @ rotation.T
    rays /= np.linalg.norm(rays,axis=-1,keepdims=True)
    semantic = np.zeros((model["height"],model["width"]),dtype=np.uint8)
    depth = np.zeros_like(semantic,dtype=np.float32)
    origin = camera.matrix_world.translation
    for i,direction in enumerate(rays.reshape(-1,3)):
        hit,normal,face,distance = bvh.ray_cast(origin,Vector(direction),camera.data.clip_end)
        if hit is not None:
            semantic.flat[i] = semantic_at_hit(classes,face,hit)
            depth.flat[i] = distance
    return semantic,depth


@contextmanager
def sensor_render_settings(scene, config, model):
    """Exact restoration, including callers' non-default camera/render settings."""
    camera=scene.camera
    changes=[]
    def set_value(obj,key,value):
        changes.append((obj,key,getattr(obj,key)))
        setattr(obj,key,value)
    try:
        set_value(camera.data,'sensor_fit','HORIZONTAL')
        set_value(camera.data,'lens',model['render_fx']*camera.data.sensor_width/model['render_width'])
        set_value(camera.data,'shift_x',0.0);set_value(camera.data,'shift_y',0.0)
        for key,value in dict(resolution_x=model['render_width'],resolution_y=model['render_height'],resolution_percentage=100,
                              pixel_aspect_x=1.0,pixel_aspect_y=1.0,film_transparent=False,engine=config['render']['engine']).items():
            set_value(scene.render,key,value)
        for key,value in dict(file_format='PNG',color_mode='RGB',color_depth='8').items():set_value(scene.render.image_settings,key,value)
        for key,value in dict(view_transform=config.get('appearance',{}).get('view_transform','AgX'),look='None',exposure=0.0,gamma=1.0).items():set_value(scene.view_settings,key,value)
        if runtime.info and runtime.info["backend"] != "CPU":
            # Temporary lossless PNG only. Keep final labels, RGB and JPEG settings unchanged.
            set_value(scene.render.image_settings, 'compression', 0)
        if scene.render.engine=='CYCLES':
            set_value(scene.cycles,'samples',config['render']['samples'])
            set_value(scene.cycles,'use_denoising',config['render']['denoise'])
        yield
    finally:
        for obj,key,value in reversed(changes):setattr(obj,key,value)


def render_sensor_rgb(scene, frame, config, scratch=None):
    """Storage-quality RGB only. Does NOT construct BVH/masks/depth/labels."""
    model=render_geometry(camera_model(config,frame),config)
    old_path=scene.render.filepath
    with tempfile.TemporaryDirectory(prefix='sensor_',dir=scratch) as temp:
        try:
            with sensor_render_settings(scene,config,model):
                scene.render.filepath=str(Path(temp)/'raw.png')
                runtime.render(scene, bpy.ops.render.render)
                clean,rgb=process_camera_rgb(read_rgb(scene.render.filepath),model,config,frame['seed'])
        finally:scene.render.filepath=old_path
    return clean,rgb,model


def actual_pose_and_obstacles(scene):
    rig = scene.objects["Jetank_Rig"]
    pos = rig.matrix_world.translation
    pose = {"x":pos.x,"y":pos.y,"yaw":rig.matrix_world.to_euler().z}
    obstacles = []
    for obj in scene.objects:
        if "collision_spec" not in obj or obj.hide_render:
            continue
        spec = json.loads(obj["collision_spec"])
        pos = obj.matrix_world.translation
        spec.update(x=pos.x,y=pos.y,yaw=obj.matrix_world.to_euler().z)
        if spec["shape"] in ("sphere","cylinder"):
            spec["radius"] = max(obj.dimensions.x,obj.dimensions.y)/2
        else:
            # Dimensions in object-aligned coordinates, independent of object yaw.
            bounds = np.array(obj.bound_box)
            scale = obj.matrix_world.to_scale()
            spec["length"] = float((bounds[:,0].max()-bounds[:,0].min())*abs(scale.x))
            spec["width"] = float((bounds[:,1].max()-bounds[:,1].min())*abs(scale.y))
        obstacles.append(spec)
    return pose,obstacles


def make_labels(scene, frame, config, model, semantic, bvh, classes):
    camera = scene.camera
    pose,obstacles = actual_pose_and_obstacles(scene)
    nearest = nearest_path(frame["layout"]["points"],[pose["x"],pose["y"]])
    targets = {}
    points,route_sign,preference = route_targets(frame["layout"]["points"],pose,
        [config["labels"][name+"_lookahead_m"] for name in ("near","far")],config["labels"].get("waypoint_direction"))
    for index,name in enumerate(("near","far")):
        point = points[index] if points is not None else None
        uv = project(point,camera,model) if point is not None else None
        in_frame = bool(uv is not None and 0 <= uv[0] < model["width"] and 0 <= uv[1] < model["height"])
        visible = False
        if in_frame:
            delta = Vector(point)-camera.matrix_world.translation
            hit,normal,face,distance = bvh.ray_cast(camera.matrix_world.translation,delta.normalized(),delta.length+0.015)
            visible = hit is not None and semantic_at_hit(classes,face,hit) == 1 and (hit-Vector(point)).length < 0.018
        targets[name] = {"world_xyz_m":point,"uv_px":uv,"in_frame":in_frame,"visible":visible,"direction_valid":points is not None,
                         "xy_normalized": [2*uv[0]/model["width"]-1,2*uv[1]/model["height"]-1] if visible else None}
    count = int(np.count_nonzero(semantic == 1))
    road_visible = count >= max(config["labels"]["min_track_pixels"], math.ceil(semantic.size*config["labels"]["min_track_fraction"]))
    actions = swept_actions(pose,obstacles,config)
    return {"scenario":frame["scenario"],"frame_seed":frame["seed"],"layout_seed":frame["layout"]["layout_seed"],
            "initial_frame_seed":frame.get('initial_frame_seed',frame['seed']),"sampling_attempts":frame.get('sampling_attempts',1),
            "pose_world_m_rad":pose,"cross_track_error_m":nearest[5],"heading_error_rad":wrap(pose["yaw"]-nearest[4]),
            "off_track":nearest[0]>config["track"]["off_track_threshold_m"],"road_visible":road_visible,
            "road_pixels":count,"targets":targets,"blocked":not actions["straight"],"free_paths":actions,
            "waypoint_direction":config["labels"].get("waypoint_direction",{"mode":"stored_order"}),
            "route_traversal_sign":route_sign,"heading_direction_preference":preference,
            "collision_label_scope":"finite swept footprint, including clearance margin; not a safe policy or global path",
            "camera": {**model,"world_from_camera_blender": [list(row) for row in camera.matrix_world]},
            "objects":obstacles,"track_line_width_m":frame["layout"]["line_width"],
            "route_id":frame['layout'].get('route_id','procedural'),
            "route_conditioning_required":bool(frame['layout'].get('reference_map')),
            "camera_response_profile":config.get('camera_response',{}).get('profile','legacy'),
            "geometry_calibration_status":config['robot'].get('dimensions_status','unmeasured')}


def capture(output, sample_id, frame, config, split="train", legacy=False, save_depth=True):
    output = Path(output)
    for directory in ("images","masks/track","masks/semantic","depth"):
        (output/directory).mkdir(parents=True,exist_ok=True)
    scene = bpy.context.scene
    camera = scene.camera
    clean_rgb,rgb,model = render_sensor_rgb(scene,frame,config,scratch=str(output))
    bvh,classes = make_bvh(scene)
    semantic,depth = visibility_and_depth(camera,model,bvh,classes)
    label = make_labels(scene,frame,config,model,semantic,bvh,classes)
    jpeg=config['image'].get('format')=='JPEG'
    paths = {"image":"images/"+sample_id+(".jpg" if jpeg else ".png"),"track_mask":"masks/track/"+sample_id+".png",
             "semantic_mask":"masks/semantic/"+sample_id+".png","range_depth":"depth/"+sample_id+".npy" if save_depth else None}
    if jpeg:
        write_jpeg(output/paths['image'],rgb,config['jpeg'])
    else:
        write_png(output/paths["image"],rgb)
    if config['image'].get('keep_clean_rgb',False):
        (output/'clean').mkdir(exist_ok=True)
        paths['clean_image']='clean/'+sample_id+'.png'
        write_png(output/paths['clean_image'],clean_rgb)
    write_png(output/paths["track_mask"],(semantic == 1).astype(np.uint8)*255)
    write_png(output/paths["semantic_mask"],semantic)
    if save_depth:
        np.save(output/paths["range_depth"],depth,allow_pickle=False)
    label.update(id=sample_id,split=split,files=paths,legacy_xy=None)
    if legacy:
        base = output/"legacy"/split
        collision_dir = base/"dataset"/("blocked" if label["blocked"] else "free")
        collision_dir.mkdir(parents=True,exist_ok=True)
        if jpeg:
            shutil.copyfile(output/paths['image'],collision_dir/(sample_id+'.jpg'))
        else:
            png_to_jpeg(output/paths["image"],collision_dir/(sample_id+".jpg"))
        target = label["targets"]["far"]
        # Loss must be masked for absent or occluded targets. Never invent (0,0) labels.
        route_allowed=not frame['layout'].get('reference_map') or frame['layout'].get('route_id')==config['labels'].get('legacy_route_id','outer')
        if label["road_visible"] and target["visible"] and route_allowed:
            x,y = target["xy_normalized"]
            xv,yv = max(0,min(100,int((x+1)*50))),max(0,min(100,int((y+1)*50)))
            xy_dir = base/"dataset_xy_test"
            xy_dir.mkdir(parents=True,exist_ok=True)
            name = "xy_%03d_%03d_%s.jpg"%(xv,yv,sample_id)
            if jpeg:
                shutil.copyfile(output/paths['image'],xy_dir/name)
            else:
                png_to_jpeg(output/paths["image"],xy_dir/name)
            label["legacy_xy"] = str((xy_dir/name).relative_to(output)).replace("\\","/")
    return label


def save_overview(path, config):
    scene = bpy.context.scene
    old_camera = scene.camera
    old_size = (scene.render.resolution_x,scene.render.resolution_y)
    data = bpy.data.cameras.new("OverviewCamera")
    camera = bpy.data.objects.new("Overview_Camera",data)
    scene.collection.objects.link(camera)
    camera.location = (0,-0.8,2.7) if config['track'].get('type')=='reference_square' else (3.8,-4.6,5.0)
    camera.rotation_euler = (Vector((0,0,0))-camera.location).to_track_quat("-Z","Y").to_euler()
    data.type = "ORTHO"
    data.ortho_scale = config['track'].get('map_side_m',3.0)*1.65
    scene.camera = camera
    scene.render.resolution_x,scene.render.resolution_y = 960,720
    scene.render.filepath = str(Path(path).resolve())
    bpy.ops.render.render(write_still=True)
    scene.camera = old_camera
    scene.render.resolution_x,scene.render.resolution_y = old_size
    bpy.data.objects.remove(camera,do_unlink=True)


def setup_viewport(config=None):
    from mathutils import Quaternion
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                space = area.spaces.active
                photographic=(config or {}).get('appearance',{}).get('mode')=='photo_textured'
                space.shading.type = "MATERIAL" if photographic else "SOLID"
                if photographic:
                    space.shading.use_scene_lights = True
                    space.shading.use_scene_world = True
                space.shading.color_type = "MATERIAL"
                space.overlay.show_floor = False
                space.region_3d.view_distance = 2.5 if photographic else 5.8
                space.region_3d.view_location = (0,0,0)
                space.region_3d.view_rotation = Quaternion((0.86,0.36,0.15,0.32)).normalized()
                space.show_region_ui = True


def pack_references(project):
    # Preserve generated albedo and relief inside the saved scene as well.
    for img in bpy.data.images:
        if img.source=='FILE' and img.filepath and not img.packed_file:
            img.pack()
    root = Path(project).parent
    refs = sorted((root/'drive-download-20261113T043451Z-1-001').glob('*.jpg'))+[next((root/"dataset"/"blocked").glob("*.jpg"),None),
            next((root/"dataset"/"free").glob("*.jpg"),None),next((root/"dataset_xy_test").glob("*.jpg"),None)]
    names = []
    for path in refs:
        if path:
            img = bpy.data.images.load(str(path.resolve()),check_existing=True)
            img.pack()
            img.name = "REFERENCE_"+path.parent.name
            names.append(str(path.relative_to(root)))
    bpy.context.scene["reference_images"] = json.dumps(names)
