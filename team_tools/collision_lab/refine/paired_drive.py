# SPDX-License-Identifier: GPL-3.0-or-later
"""Run evaluate_model on static courses with an exact camera-pose RGB cache.

Supply --rgb-archive PATH to the previous episode directory (not its parent).
Only the pose and the sensor PNG path are used. Dynamics, inference, controller
and termination always run again. Novel poses are rendered by Cycles as usual.
"""
from collections import defaultdict, deque
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/"virtual_track"))
import evaluate_model as ev
import renderer

arg=sys.argv.index("--rgb-archive")
archive=Path(sys.argv[arg+1])
del sys.argv[arg:arg+2]
assert "--course" in sys.argv and "--episodes" in sys.argv and sys.argv[sys.argv.index("--episodes")+1]=="1"
reference=json.loads((archive/"scene.json").read_text(encoding="utf8"))["frame"]
settings=json.loads((archive/"config.json").read_text(encoding="utf8"))
cache=defaultdict(deque)
with (archive/"trajectory.jsonl").open(encoding="utf8") as f:
    for line in f:
        row=json.loads(line)
        pose=tuple(float(np.float32(row["pose_before"][key])) for key in ("x","y","yaw"))
        cache[pose].append(archive/row["image"])
render=ev.render_sensor_rgb
compress=ev.jpeg_preview
uses_cache=False
hits=total=0


def sensor(scene,frame,config,scratch=None):
    global hits,total,uses_cache
    if total==0:
        assert json.loads(json.dumps(frame))==reference,"static scene does not match"
        assert json.loads(json.dumps(config))==settings,"sensor config does not match"
    total+=1
    rig=scene.objects["Jetank_Rig"]
    key=(rig.location.x,rig.location.y,rig.rotation_euler.z)
    uses_cache=bool(cache.get(key))
    if uses_cache:
        hits+=1
        return None,(renderer.read_rgb(cache[key].popleft())*255).round().astype(np.uint8),None
    return render(scene,frame,config,scratch=scratch)


def sensor_jpeg(rgb,*args):
    # PNGs already store the post-JPEG bytes submitted to inference.
    return (rgb,None) if uses_cache else compress(rgb,*args)


ev.render_sensor_rgb=sensor
ev.jpeg_preview=sensor_jpeg
ev.main()
print("MATCHED_RGB",hits,total,flush=True)
