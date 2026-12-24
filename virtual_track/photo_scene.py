# SPDX-License-Identifier: GPL-3.0-or-later
"""Photo-derived materials and indoor lighting for the square reference mat."""
import json
import math
from pathlib import Path
import bpy
from mathutils import Vector

ROOT=Path(__file__).resolve().parent


def image_texture(nodes,path,non_color=False):
    node=nodes.new('ShaderNodeTexImage')
    node.image=bpy.data.images.load(str((ROOT/path).resolve()),check_existing=True)
    node.image.colorspace_settings.name='Non-Color' if non_color else 'sRGB'
    node.interpolation='Linear'
    return node


def photographic_material(name,path,roughness,repeat_m=None,relief=None):
    mat=bpy.data.materials.new(name);mat.use_nodes=True
    nodes=mat.node_tree.nodes;links=mat.node_tree.links
    bsdf=nodes.get('Principled BSDF')
    bsdf.inputs['Roughness'].default_value=roughness
    bsdf.inputs['Specular IOR Level'].default_value=.18
    texture=image_texture(nodes,path)
    if repeat_m:
        coordinates=nodes.new('ShaderNodeNewGeometry')
        scale=nodes.new('ShaderNodeVectorMath');scale.operation='SCALE'
        scale.inputs['Scale'].default_value=1/repeat_m
        links.new(coordinates.outputs['Position'],scale.inputs[0]);links.new(scale.outputs['Vector'],texture.inputs['Vector'])
        bump=nodes.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.30;bump.inputs['Distance'].default_value=.00065
        links.new(texture.outputs['Color'],bump.inputs['Height']);links.new(bump.outputs['Normal'],bsdf.inputs['Normal'])
    elif relief:
        relief_node=image_texture(nodes,relief,True)
        bump=nodes.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.25;bump.inputs['Distance'].default_value=.0007
        links.new(relief_node.outputs['Color'],bump.inputs['Height']);links.new(bump.outputs['Normal'],bsdf.inputs['Normal'])
    links.new(texture.outputs['Color'],bsdf.inputs['Base Color'])
    mat.diffuse_color=(.75,.75,.75,1)
    return mat


def alternate_floor(spec):
    kind = spec['kind']
    mat = bpy.data.materials.new('Floor ' + kind)
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    bsdf = nodes.get('Principled BSDF')
    bsdf.inputs['Roughness'].default_value = spec['roughness']
    coords = nodes.new('ShaderNodeNewGeometry').outputs['Position']
    first, second = [(*rgb, 1) for rgb in spec['colors']]
    if kind == 'tile':
        tile = nodes.new('ShaderNodeTexBrick')
        tile.inputs['Color1'].default_value = first
        tile.inputs['Color2'].default_value = second
        tile.inputs['Mortar'].default_value = (*spec['grout'], 1)
        tile.inputs['Scale'].default_value = 1
        tile.inputs['Brick Width'].default_value = .30
        tile.inputs['Row Height'].default_value = .30
        tile.inputs['Mortar Size'].default_value = .003
        tile.offset = 0
        links.new(coords, tile.inputs['Vector'])
        color = tile.outputs['Color']
    elif kind in ('concrete', 'rubber', 'wood'):
        noise = nodes.new('ShaderNodeTexNoise')
        noise.inputs['Scale'].default_value = spec['scale']
        if kind == 'wood':
            grain = nodes.new('ShaderNodeVectorMath')
            grain.operation = 'MULTIPLY'
            grain.inputs[1].default_value = (1, 29, 1)
            links.new(coords, grain.inputs[0])
            coords = grain.outputs['Vector']
        links.new(coords, noise.inputs['Vector'])
        ramp = nodes.new('ShaderNodeValToRGB')
        ramp.color_ramp.elements[0].color = first
        ramp.color_ramp.elements[1].color = second
        links.new(noise.outputs['Fac'], ramp.inputs['Fac'])
        color = ramp.outputs['Color']
    else:
        raise ValueError('Unknown floor material: ' + kind)
    links.new(color, bsdf.inputs['Base Color'])
    return mat


def create_surfaces(config,cube):
    appearance=config.get('appearance',{})
    if appearance.get('mode')!='photo_textured':return False
    environment = appearance.get('environment', {})
    floor_spec = environment.get('floor')
    carpet = (alternate_floor(floor_spec) if floor_spec else
              photographic_material('Actual carpet fibres', appearance['carpet_albedo'], .94, appearance['carpet_repeat_m']))
    cube('Floor',(0,0,-.04),(10,10,.08),carpet)
    if config['track'].get('type') == 'random_cycle':
        return True  # The renderer lays a single black ribbon directly over this floor.
    side=config['track']['map_side_m']
    mesh=bpy.data.meshes.new('Reference_mat_surface')
    mesh.from_pydata([(-side/2,-side/2,.003),(side/2,-side/2,.003),(side/2,side/2,.003),(-side/2,side/2,.003)],[],[(0,1,2,3)])
    mesh.update();uv=mesh.uv_layers.new(name='PhotoUV')
    for loop,coordinate in zip(mesh.loops,[(0,0),(1,0),(1,1),(0,1)]):uv.data[loop.index].uv=coordinate
    mat=photographic_material('Actual printed paper and folds',appearance['mat_albedo'],environment.get('mat_roughness', .70),relief=appearance['mat_relief'])
    if 'mat_tint' in environment:
        nodes, links = mat.node_tree.nodes, mat.node_tree.links
        base = nodes.get('Principled BSDF').inputs['Base Color']
        texture = base.links[0].from_socket
        tint = nodes.new('ShaderNodeMixRGB')
        tint.blend_type = 'MULTIPLY'
        tint.inputs[0].default_value = 1
        tint.inputs[2].default_value = (*environment['mat_tint'], 1)
        links.new(texture, tint.inputs[1])
        links.new(tint.outputs['Color'], base)
    obj=bpy.data.objects.new('Square_Mat',mesh);bpy.context.collection.objects.link(obj);obj.data.materials.append(mat)
    obj['semantic_id']=0;obj['semantic_texture']=appearance['mat_semantic'];obj['surface_side_m']=side
    return True


def configure_lighting(scene,frame,config):
    a=config.get('appearance',{})
    if a.get('mode')!='photo_textured':return
    illumination=frame['layout'].get('illumination_gain',1.0)
    bg=scene.world.node_tree.nodes.get('Background')
    bg.inputs[0].default_value=(*a['ambient_rgb'],1)
    bg.inputs[1].default_value=a['ambient_strength']*illumination
    ceiling=scene.objects['Ceiling_Light'];ceiling.location=(-.2,.15,2.3)
    ceiling.data.energy=a['ceiling_watts']*illumination
    ceiling.data.color=tuple(a['ceiling_rgb']);ceiling.data.shape='RECTANGLE';ceiling.data.size=2.2;ceiling.data.size_y=1.6
    sun=scene.objects['Window_Light'];sun.data.energy=a['sun_strength']*illumination
    sun.data.color=tuple(a['window_rgb']);sun.data.angle=math.radians(12)
    sun.rotation_euler=(math.radians(32),math.radians(-32),math.radians(-25))
    bpy.ops.object.light_add(type='AREA',location=(.8,-.1,1.15))
    light=bpy.context.object;light.name='Soft_window_fill'
    light.rotation_euler=(Vector((-.35,.2,0))-light.location).to_track_quat('-Z','Y').to_euler()
    light.data.shape='RECTANGLE';light.data.size=1.1;light.data.size_y=.75
    light.data.energy=a['window_watts']*illumination;light.data.color=tuple(a['window_rgb'])
    env = a.get('environment', {}).get('lighting')
    if env:
        bg.inputs[1].default_value *= env['ambient']
        ceiling.data.energy *= env['ceiling']
        sun.data.energy *= env['sun']
        light.data.energy *= env['fill']
        ceiling.data.color = env['tint']
        sun.data.color = env['sun_tint']
        light.data.color = env['tint']
        sun.rotation_euler.z += math.radians(env.get('sun_azimuth_offset_deg', 0))
        sun.data.angle = math.radians(env.get('sun_angle_deg', 12))


def room_detail(config,cube,material):
    if config.get('appearance',{}).get('mode')!='photo_textured':return
    wall=material('Warm neutral room wall',(.54,.50,.44),.9)
    metal=material('Brushed aluminium frames',(.42,.44,.44),.38)
    dark=material('Black case panels',(.025,.029,.029),.65)
    obj=cube('Reference_back_wall',(0,1.35,.75),(2.7,.055,1.5),wall,5)
    obj['collision_spec']=json.dumps({'shape':'box','length':2.7,'width':.055,'height':1.5,'collidable':True})
    for z in (.035,.075):cube('Wall_base_rail',(0,1.312,z),(2.7,.018,.018),metal,5)
    for x,y,yaw in ((-.88,.25,math.pi/2),(.85,.38,math.pi/2),(-.75,-.65,math.pi/2),(.34,-1.05,0)):
        obj=cube('Aluminium_equipment_case',(x,y,.27),(.43,.12,.54),dark,2,yaw)
        obj['collision_spec']=json.dumps({'shape':'box','length':.43,'width':.12,'height':.54,'collidable':True})
        for z in (.025,.515):
            for side in (-1,1):
                cube('Case_horizontal_trim',(x-side*.065*math.sin(yaw),y+side*.065*math.cos(yaw),z),(.44,.012,.014),metal,2,yaw)
        for sign in (-1,1):
            dx=sign*.21*math.cos(yaw);dy=sign*.21*math.sin(yaw)
            cube('Case_vertical_trim',(x+dx,y+dy,.27),(.014,.14,.54),metal,2,yaw)
    # A few thin metal legs beyond the mat give the reference room a real scale.
    for x in (-.34,.02,.36):
        for name,location,dimensions,mat in (('Chair_leg',(x,-.95,.23),(.025,.025,.46),metal),
                                             ('Chair_foot',(x,-.95,.045),(.17,.04,.045),dark)):
            obj=cube(name,location,dimensions,mat,2)
            obj['collision_spec']=json.dumps({'shape':'box','length':dimensions[0],'width':dimensions[1],'height':dimensions[2],'collidable':True})
