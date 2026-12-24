# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender-only, independent synthetic groups for continuing a v6 collision head."""
import argparse
import json
import math
from pathlib import Path
import random
import sys

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT/"virtual_track"), str(ROOT/"mobilenetv2_tools")]
from camera_effects import write_jpeg
from collect_road import pose_candidate
from course import COLORS, SHAPES, make_frame, solid, fork_offset
from cycles_runtime import runtime
from geometry import collides, initial_pose_clear, load_config, sample_layout
from renderer import (actual_pose_and_obstacles, build_scene, camera_model, make_bvh,
                      render_sensor_rgb, visibility_and_depth)


def object_at(rng, pose, x, y, shape, tone, scale=1., yaw=0., index=0):
    c, s = math.cos(pose["yaw"]), math.sin(pose["yaw"])
    obj = solid("train_%d" % index, pose["x"]+c*x-s*y, pose["y"]+s*x+c*y, shape, tone)
    obj["yaw"] = pose["yaw"]+yaw
    for key in ("length","width","height","radius"):
        obj[key] *= scale
    if shape != "sphere":
        obj["height"] *= rng.uniform(.63,1.23)
    return obj


def corridor(frame, rng, group, x):
    """Counterfactual pairs on the same road and camera, at successive approach distances."""
    i = group % 8
    shapes = list(SHAPES)
    colors = list(COLORS)
    if i < 5:
        kinds = [shapes[(3+i) % 4], shapes[i % 4]]
    else:
        kinds = [rng.choice(shapes) for _ in range(2)]
    tones = rng.sample(colors, 2)
    def obstacles(width, offset=0., types=kinds):
        result = []
        for idx, side in enumerate((1, -1)):
            item = solid(f"train_{idx}", x, 0, types[idx], tones[idx])
            item["y"] = offset + side * (width + item["width"]) / 2
            result.append(item)
        return result

    # Keep dimensions fixed in the first pair. Some tilted or shifted
    # starts can turn a nominally wide gate into a physical contact.
    yield "normal", obstacles(.26)
    yield "tight", obstacles(rng.choice([.16,.175,.18,.185,.19]))
    yield "wide", obstacles(rng.choice([.245,.255,.27,.30,.32,.36]))
    yield "offset", obstacles(.26, rng.choice([-1,1]) * rng.uniform(.038,.089))
    # Vary the pair independently of both opening and paint colour.
    yield "change", obstacles(.26, types=[rng.choice(shapes),rng.choice(shapes)])
    if group % 3 == 0:
        yield "boxes", obstacles(.18, types=["box","box"])
    elif group % 3 == 1:
        barrier = solid("train_0",x,0,"board",rng.choice(colors))
        barrier["width"] = rng.uniform(.50,.74)
        yield "wall", [barrier]
    else:
        yield "center", [solid("train_0",x,rng.uniform(-.055,.055),rng.choice(shapes),tones[0])]


def entry(frame, rng, group, x):
    # Compare a centered passage at multiple points of entry against
    # nearby closed gates and one-sided clipping cases in the same light.
    colors = rng.sample(list(COLORS),2)
    kinds = (["board","box"],["sphere","board"],["cylinder","sphere"],
             ["box","cylinder"],["box","box"])[group%5]
    def pair(at, width, offset=0, shapes=kinds):
        result=[]
        for i,sign in enumerate((1,-1)):
            obj=solid(f"train_{i}",at,0,shapes[i],colors[i])
            obj["y"]=offset+sign*(width+obj["width"])/2
            result.append(obj)
        return result

    yield "normal",pair(x,.26)
    alt = frame["pose"]["x"] + rng.uniform(.065,.20)
    yield "change",pair(alt,rng.choice([.26,.28,.30]),shapes=rng.sample(list(SHAPES),2))
    near = frame["pose"]["x"] + rng.uniform(.198,.254)
    yield "tight",pair(near,rng.choice([.16,.18,.18,.19]))
    yield "offset",pair(near,.26,rng.choice([-1,1])*rng.uniform(.048,.103))
    if group%2:
        yield "wall",[solid("train_0",near,0,"board",colors[0])]
    else:
        yield "wide",pair(near,.30)


def scenes(frame, rng, group, domain):
    pose = frame["pose"]
    colors, shapes = list(COLORS), list(SHAPES)
    def color():
        return rng.choice(colors)
    def pair(x, y, scale, shape, tone, angle):
        obj = object_at(rng,pose,x,y,shape,tone,scale,angle)
        flat = dict(obj,collidable=False,height=.004,shape="cylinder" if shape=="sphere" else shape)
        return [obj], [flat]

    if domain in ("finish","merge"):
        # Flat finish paint is deliberately also present behind a real barrier.
        yield "open",[]
        shape=rng.choice(shapes)
        a,b=pair(rng.uniform(.20,.335),rng.uniform(-.086,.086),rng.uniform(.55,1.17),
                 shape,color(),rng.uniform(-.1,.1))
        yield "solid",a
        yield "print",b
        return
    if domain=="passage":
        yield "clear",[]
        tones=[color(),color()]
        kinds=[shapes[group%4],shapes[(group+1)%4]]
        x=rng.uniform(.18,.37)
        for w in (.18,.26,.30):
            pair_objects=[]
            for i,sign in enumerate((1,-1)):
                # Keep the obstacle pair aligned with the road, not the camera.
                shape=kinds[i] if w>.2 else "box"
                o=solid(f"train_{i}",pose["x"]+x,0,shape,tones[i])
                o["y"]=sign*(w+o["width"])/2
                pair_objects.append(o)
            yield ("wide" if w>.2 else "narrow"),pair_objects
        for d in (rng.uniform(.205,.273),rng.uniform(.31,.48)):
            wall=solid("train_0",pose["x"]+d,0,"board",color())
            wall["width"]=rng.uniform(.47,.76)
            yield "wall",[wall]
        return
    if domain=="approach":
        # Aim along a bend or a junction. Use the same two objects at
        # two widths to separate clearance from changes in appearance.
        yield "open", []
        shape = rng.choice(["box","cylinder","board"])
        tone = color()
        x = rng.uniform(.20,.36)
        for width in (rng.uniform(.158,.193),rng.uniform(.265,.355)):
            pair_objects=[]
            for i,sign in enumerate((-1,1)):
                obj=object_at(rng,pose,x,0,shape,tone,.9,index=i)
                obj["height"]=.12
                y=sign*(obj["width"]+width)/2
                obj.update(x=obj["x"]-math.sin(pose["yaw"])*y,y=obj["y"]+math.cos(pose["yaw"])*y)
                pair_objects.append(obj)
            yield "gap",pair_objects
        wall=object_at(rng,pose,rng.uniform(.235,.415),0,"board",color())
        wall["width"]=rng.uniform(.41,.73)
        yield "wall",[wall]
        for sign in (-1,1):
            yield "edge",[object_at(rng,pose,rng.uniform(.208,.283),sign*rng.uniform(.067,.138),
                                    "sphere" if group%2 else "box",color(),rng.uniform(.40,.80))]
        return

    # Matched positive and negative photographs stay in the same split.
    typ = shapes[group%4]
    a,b = pair(rng.uniform(.282,.352),rng.uniform(-.04,.04),rng.uniform(.74,1.15),
               typ, colors[(group//4)%len(colors)], rng.uniform(-.24,.24))
    yield "solid", a
    yield "print", b
    if domain=="course":
        for k, width in enumerate((rng.choice([.155,.175,.18,.19]),rng.choice([.21,.23,.24,.255]),
                                   rng.choice([.26,.28,.30,.32,.36]))):
            offset = rng.uniform(-.014,.014)
            x = rng.uniform(.215,.368)
            obs = []
            for i,sign in enumerate((-1,1)):
                t = "box" if group%3==0 else rng.choice(shapes)
                obj = object_at(rng,pose,x,0,t,color(),rng.uniform(.72,1.12),index=i)
                y = offset+sign*(obj["width"]+width)/2
                obj.update(x=obj["x"]-math.sin(pose["yaw"])*y, y=obj["y"]+math.cos(pose["yaw"])*y)
                obs.append(obj)
            yield "gap_%d"%round(100*width), obs
        # Repeat approaches from different distances, including seemingly open space.
        yield "front", [object_at(rng,pose,rng.uniform(.244,.427),rng.uniform(-.07,.07),
                                   rng.choice(shapes),color(),rng.uniform(.50,1.06))]
        yield "open", []
    else:
        a,b = pair(rng.uniform(.205,.272),rng.uniform(-.089,.089),rng.uniform(.21,.41),
                   rng.choice(shapes),color(),rng.uniform(-1.45,1.45))
        yield "small", a
        yield "small_print", b
        yield "open", []

    for sign in (-1,1):
        typ = rng.choice(["box","sphere","sphere","cylinder","board"])
        side = rng.uniform(.067,.157)
        obj = object_at(rng,pose,rng.uniform(.19,.295),sign*side,typ,
                        color(),rng.uniform(.32,.71),rng.uniform(-.30,.30))
        yield "corner", [obj]
        obj = object_at(rng,pose,rng.uniform(.27,.395),sign*rng.uniform(.09,.224),typ,
                        color(),rng.uniform(.45,.95),rng.uniform(-.33,.33))
        yield "turn", [obj]


def capture(domain, group, seed, dest, cfg):
    rng = random.Random(seed)
    layout = sample_layout(cfg,seed)
    if domain in ("corridor","entry"):
        mode = "full" if group % 4 in (0, 1) else "gap"
        frame = make_frame(layout, mode, seed, 26)
        gate_x = frame["course"]["start"] + (.47 if mode=="gap" or group%4==0 else 2.19)
        # Distant scenery stays visible but outside every possible motion sweep.
        background = [o for o in frame["objects"] if o["x"] > gate_x+.58]
        d = rng.uniform(.20,.34) if group % 5 not in (1,3) else rng.uniform(.083,.205)
        if group % 11 == 0:
            d = rng.uniform(.34,.41)
        if domain=="entry":
            d = rng.uniform(.165,.260)
        tol = .015 if group%7==3 else .005
        frame["pose"].update(x=gate_x-d, y=rng.uniform(-tol,tol), yaw=rng.uniform(-2*tol,2*tol))
    elif domain=="merge":
        # Vary distance, approach angle and illumination at the end of an
        # open curve. A floor marking can enter the frame from either side.
        frame=make_frame(layout,"full",seed)
        side = rng.choice([-1,1])
        if group%3:
            d=rng.uniform(.129,.220)
            y=side*rng.uniform(-.012,.016)
            yaw=rng.uniform(-.17,.17)
        else:
            d=rng.uniform(.39,.60)
            y=side*rng.uniform(.0,.05)
            yaw=-side*rng.uniform(.18,.54)
        frame["pose"].update(x=frame["course"]["finish"]-d,y=y,yaw=yaw)
    elif domain in ("finish","passage"):
        frame=make_frame(layout,rng.choice(["straight","full","fork_left","fork_right"]),seed)
        x=(frame["course"]["finish"]-rng.uniform(.005,.43) if domain=="finish"
           else frame["course"]["start"]+rng.uniform(.0,.29))
        frame["pose"].update(x=x,y=rng.uniform(-.014,.014),yaw=rng.uniform(-.085,.085))
    elif domain=="approach":
        frame=make_frame(layout,"fork_left",seed)
        side=rng.choice([-1,1])
        u=rng.uniform(-.20,1.06)
        heading=math.atan((fork_offset(u+.005)-fork_offset(u-.005))*side/.01)
        frame["pose"].update(x=frame["course"]["forks"][0]+u,
                             y=side*fork_offset(u)+rng.uniform(-.03,.03),
                             yaw=heading+rng.uniform(-.23,.23))
    elif domain=="course":
        frame = make_frame(layout, "straight" if group%4 else "fork_left", seed)
        frame["pose"].update(y=rng.uniform(-.028,.028),yaw=rng.uniform(-.16,.16))
    else:
        pose = pose_candidate(layout["points"],layout["camera"],"occlude_near",rng,group%2)
        frame = dict(layout=layout,pose=pose,seed=seed)
    frame["objects"] = background if domain in ("corridor","entry") else []
    # Create reusable primitives once per layout, then update poses/materials.
    for i in range(2):
        for t in ("box","cylinder","sphere"):
            frame["objects"].append(solid(f"pool{i}_{t}",3,3,t,"주황"))
    scene = build_scene(frame,cfg)
    pool = {o["name"]:scene.objects[o["name"]] for o in frame["objects"] if o["name"].startswith("pool")}
    # Only obstacle identities matter for the first-hit pixel test. The floor
    # semantic lookup is unnecessary and removing it does not alter the RGB material.
    for obj in scene.objects:
        if "semantic_texture" in obj:
            del obj["semantic_texture"]
    records = []
    split="val" if group%6==5 else "train"
    if domain in ("corridor","entry"):
        split = "train" if group<90 else ("val" if group<108 else "test")
    if domain=="merge":
        split="val" if group%5==4 else "train"
    if domain=="entry":
        split="train" if group<60 else "val"
        variants=entry(frame,rng,group,gate_x)
    elif domain=="corridor":
        variants=corridor(frame,rng,group,gate_x)
    else:
        variants=scenes(frame,rng,group,domain)
    for number,(case,objects) in enumerate(variants):
        for obj in pool.values():
            obj.hide_render = True
        for i,item in enumerate(objects):
            kind = "box" if item["shape"]=="board" else item["shape"]
            obj = pool[f"pool{i}_{kind}"]
            obj.hide_render = False
            obj.location=(item["x"],item["y"],item["height"]/2)
            obj.rotation_euler.z=item["yaw"]
            obj.scale=(item["length"],item["width"],item["height"]) if kind=="box" else (
                item["radius"]/.06,)*3 if kind=="sphere" else (item["radius"]/.054,item["radius"]/.054,item["height"]/.16)
            obj["collision_spec"]=json.dumps(item)
            obj["semantic_id"]=20+i
            obj.active_material.node_tree.nodes.get("Principled BSDF").inputs["Base Color"].default_value=(*item["color"],1.)
        bpy.context.view_layer.update()
        pose, obstacles = actual_pose_and_obstacles(scene)
        if not initial_pose_clear(pose,obstacles,cfg,layout["camera"]):
            continue
        # All walls and furniture are retained if within reach of any 1.5 s motion.
        colliders = [o for o in obstacles if o.get("collidable",True) and
                     collides(pose, [o], dict(length_m=.92,width_m=.92))]
        if any(not o.get("name","").startswith("train_") for o in colliders):
            continue
        if colliders:
            sem,depth = visibility_and_depth(scene.camera,camera_model(cfg,frame),*make_bvh(scene))
            for obj in colliders:
                label = 20+int(obj["name"].split("_")[-1])
                obj["pixels"] = int(np.count_nonzero(sem==label))
                if obj["shape"] in ("sphere","cylinder"):
                    assert abs(obj["radius"]-objects[label-20]["radius"]) < 1e-5
        key = f"{domain}_{seed}_{number:02d}"
        frame["objects"] = objects
        _, rgb, _ = render_sensor_rgb(scene,frame,cfg,scratch=str(dest))
        write_jpeg(dest/"images"/(key+".jpg"),rgb,cfg["jpeg"])
        records.append(dict(id=key,domain=domain,seed=seed,group=group,case=case,pose=pose,
                            obstacles=colliders,objects=objects,split=split))
        print("EXAMPLE",key,case,[o["pixels"] for o in colliders],flush=True)
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    parser.add_argument("domain",choices=["mat","course","approach","finish","passage","corridor","entry","merge"])
    parser.add_argument("first",type=int)
    parser.add_argument("end",type=int)
    args = parser.parse_args(sys.argv[sys.argv.index("--")+1:])
    cfg=load_config()
    cfg["track"]["routes"]=["outer"]
    cfg["render"].update(samples=4,engine="CYCLES")
    cfg["randomization"].update(illumination_gain_range=[.85,1.15],camera_height_jitter_m=.005,
                                camera_pitch_jitter_deg=2.5)
    if args.domain in ("corridor","entry","merge"):
        cfg["randomization"].update(illumination_gain_range=[.92,1.08],
                                     camera_height_jitter_m=0.,camera_pitch_jitter_deg=0.)
    runtime.configure("AUTO")
    (args.out/"images").mkdir(parents=True,exist_ok=True)
    for group in range(args.first,args.end):
        seed = 7122810 + group*97 + ("mat","course","approach","finish","passage","corridor","entry","merge").index(args.domain)*500000
        output=args.out/f"{args.domain}_{group:03d}.json"
        if output.exists() and json.loads(output.read_text(encoding="utf8")):
            continue
        for attempt in range(24):
            records=capture(args.domain, group, seed+attempt*1087, args.out,cfg)
            if records:
                break
        if not records:
            raise RuntimeError("No valid training examples in layout")
        output.write_text(json.dumps(records,ensure_ascii=False),encoding="utf8")
        print("GROUP",args.domain,group,len(records),flush=True)


if __name__=="__main__":
    main()
