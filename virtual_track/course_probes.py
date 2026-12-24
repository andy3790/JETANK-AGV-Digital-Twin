# SPDX-License-Identifier: GPL-3.0-or-later
"""Matched fixed-pose comparisons. These frames never advance the driving simulation."""
from pathlib import Path
import json
import numpy as np

from course import SHAPES, COLORS, solid, gate, make_frame
from course_control import confidence
from geometry import collides
from jetank_ml.motion import Trace, candidates
from jetank_ml.common import write_json


def cases(start, width):
    """Keep the front edge at 25.5 cm from the body centre and match footprint."""
    edge = start+.255
    yield "empty", "", "", []
    for gap in (width,18):
        yield f"gap_{gap}", "", "", gate(edge+.0575, gap, ["box"]*2, ["회색"]*2, "Pair_")
    for shape in SHAPES:
        for tone in COLORS:
            obj = solid("Solid",edge,0.,shape,tone)
            obj["x"] += obj["length"]/2
            yield "solid", shape, tone, [obj]
            # A flush coloured floor marking with the same footprint and albedo.
            flat = dict(obj, name="Print", height=.004, collidable=False,
                        shape="cylinder" if shape=="sphere" else shape)
            yield "flat", shape, tone, [flat]


def intersects(trace, pose, obstacles, robot):
    # These tests always face +x. Labels are a physical contact check, not an
    # observability/uncertainty label from the training dataset.
    assert abs(pose["yaw"]) < 1e-6
    return any(collides(dict(x=pose["x"]+x,y=pose["y"]+y,yaw=yaw), obstacles,robot)
               for x,y,yaw in trace.points)


def run(output, config, layout, seed, width, spec, bridge):
    from camera_effects import jpeg_preview
    from renderer import actual_pose_and_obstacles, build_scene, render_sensor_rgb, write_png
    folder = Path(output)/"probes"
    folder.mkdir()
    ego = [0.,0.]
    motions = candidates(spec,ego)
    index, = np.flatnonzero(np.isclose(motions[:,0],.16) & np.isclose(motions[:,1],0))
    trace = Trace(motions[index],spec)
    frame = make_frame(layout,"straight",seed)
    rows = []
    scenes = list(cases(frame["pose"]["x"],width))
    for i,(kind,shape,tone,objects) in enumerate(scenes):
        frame["objects"] = objects
        scene = build_scene(frame,config)
        _, rgb, _ = render_sensor_rgb(scene,frame,config,scratch=str(folder))
        rgb, _ = jpeg_preview(rgb,config["jpeg"],folder)
        bridge.submit(rgb,ego)
        image = f"{i:02d}.png"
        write_png(folder/image,rgb)
        prediction = bridge.wait()
        p, allow = confidence(prediction["outputs"][0],spec)
        if not np.allclose(motions,prediction["motions"]):
            raise ValueError("Probe motion mismatch")
        pose, obstacles = actual_pose_and_obstacles(scene)
        hit = intersects(trace,pose,obstacles,config["robot"])
        if hit != (kind in ("solid","gap_18")):
            raise ValueError(f"Unexpected physical probe label for {kind} {shape} {tone}")
        rows.append(dict(kind=kind, shape=shape, tone=tone, hit=hit, allow=bool(allow[index]),
                         probabilities=p[index].tolist(), image=image, objects=objects))
        print("SIM_PROBE "+json.dumps([i+1,len(scenes)]),flush=True)
    solids = [r for r in rows if r["kind"]=="solid"]
    flats = [r for r in rows if r["kind"]=="flat"]
    report = dict(seed=seed, candidate=spec["motion"]["candidates"][index], ego=ego,
                  pairs=len(solids), unsafe_allows=sum(s["allow"] for s in solids),
                  flat_rejections=sum(not f["allow"] for f in flats),
                  paired_success=sum(not s["allow"] and f["allow"] for s,f in zip(solids,flats)),
                  rows=rows)
    write_json(folder/"results.json",report)
    return report
