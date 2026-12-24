"""Assemble a road-only Jetson ZIP. Reuse the exact camera, actuator watchdog and TensorRT source."""
import argparse
import ast
import json
from pathlib import Path
import shutil
import tempfile
from zipfile import ZIP_DEFLATED,ZipFile
import numpy as np
from build_field_kit import notebook
from field_recordings import ROOT,load,save,sha
from image_follow_data import OUTPUT

RUNTIME=ROOT/"team_tools/jetson_upload"


def definitions(file,names):
    content=file.read_text(encoding="utf8")
    lines=content.splitlines(True)
    nodes={n.name:n for n in ast.parse(content).body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
    sections=[]
    for name in names:
        n=nodes[name]
        start=min([n.lineno]+[d.lineno for d in n.decorator_list])
        sections.append("".join(lines[start-1:n.end_lineno]).rstrip())
    return "\n\n\n".join(sections)+"\n"


def controller_hash(kit, settings):
    import hashlib
    h=hashlib.sha256()
    for n in ("auto_track.py","image_follow.py","mat_drive.py","mat_runtime.py","drive_hardware.py","mat_ui.py"):
        h.update((n+"\n"+sha(kit/n)+"\n").encode("ascii"))
    for name in ("mat_context.py", "mat_features.so"):
        if (kit/name).is_file():
            h.update((name+"\n"+sha(kit/name)+"\n").encode("ascii"))
    h.update(json.dumps(settings,sort_keys=True,separators=(",",":")).encode("utf8"))
    return h.hexdigest()


def arm_features(binary):
    # ELF64, little-endian, shared object, EM_AARCH64. The embedded helper has no runtime dependencies.
    header = Path(binary).read_bytes()
    if (len(header) < 64 or header[:6] != bytes.fromhex("7F454C460201")
            or int.from_bytes(header[16:18], "little") != 3
            or int.from_bytes(header[18:20], "little") != 183):
        raise ValueError("Expected a 64-bit Linux AArch64 shared library")
    return header


def build(out,name,archive,hardware_max,qualification=None,feature_library=None):
    if not np.isfinite(hardware_max) or not .40<=hardware_max<=1.:
        raise ValueError("Invalid hardware output ceiling")
    model=OUTPUT/"model" if name=="steering" else out/name
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        folder=Path(tmp)/"JETANK_Drive";folder.mkdir()
        for n in ("auto_track.py","image_follow.py","mat_context.py","mat_drive.py","mat_runtime.py","mat_ui.py","road_clips.py"):
            (folder/n).write_bytes((RUNTIME/n).read_bytes().replace(b"\r\n", b"\n"))
        if feature_library is not None:
            (folder/"mat_features.so").write_bytes(arm_features(feature_library))
        with ZipFile(OUTPUT/"JETANK_TrackFollow.zip") as old:
            (folder/"road_log.py").write_bytes(old.read("JETANK_Field/road_log.py"))
        imports="""from contextlib import contextmanager, ExitStack
import ctypes
from ctypes.util import find_library
import errno
import math
import os
from pathlib import Path
import select
import signal
import socket
import sys
import time
import weakref
import numpy as np
from road_log import motor_reporter
MAX_AGE, LEASE, MAX_PWM = .20, .18, 1.
MEAN = np.float32([.485,.456,.406])
STD = np.float32([.229,.224,.225])
"""
        source=imports+"\n"+definitions(RUNTIME/"jetank_setup.py",["_build_core","motor_lock"])+definitions(RUNTIME/"field_panel.py",["MaskRunner"])+definitions(RUNTIME/"road_lab.py",["initialize_pose","Camera","motor_worker"])
        # Bind the same envelope at the independent motor boundary. Legacy road_lab
        # callers retain forward-only validation through the worker's default.
        source += definitions(RUNTIME/"mat_drive.py", ["inner_reverse_limit"])
        source += "\nfrom functools import partial\nmotor_worker = partial(motor_worker, reverse_limit=inner_reverse_limit)\n"
        cli=(RUNTIME/"road_lab.py").read_text(encoding="utf8").split('if __name__ == "__main__"',1)[1]
        (folder/"drive_hardware.py").write_text(source+'\nif __name__ == "__main__"'+cli,encoding="utf8",newline="\n")
        # Drop calibration and virtual-ground code from the actual upload.
        dispatch = ("\nfrom functools import partial\n"
                    "from mat_context import trace_camera_rows\n"
                    "trace_stripe = partial(trace_stripe, row_solver=trace_camera_rows)\n")
        (folder/"auto_track.py").write_text("import numpy as np\nimport cv2\nROWS=np.arange(216,35,-10)\nMAX_AGE=.20\n"+definitions(RUNTIME/"auto_track.py",["image_stripe","trace_stripe"])+dispatch,encoding="utf8",newline="\n")
        (folder/"image_follow.py").write_text("import cv2\nimport numpy as np\nfrom auto_track import image_stripe, trace_stripe\n"+definitions(RUNTIME/"image_follow.py",["edge_pigment","bright_stripe","visible_path"]),encoding="utf8",newline="\n")
        (folder/"road.onnx").write_bytes((model/"auto_track.onnx").read_bytes())
        with np.load(model/"mask_reference.npz") as refs:
            np.savez_compressed(folder/"reference.npz",**{k:refs[k][:3] for k in ("bgr","logits","steering")})
        settings=load(OUTPUT/"model/auto_candidate.json")
        steering = dict(steering_policy="bottom_center", junction_policy="yellow_through", steady_bias_limit=.38,
                        verified_fork_bottom=True, confirmed_fork_reverse=True, center_return_gain=.12, mainline_rejoin_gain=.90,
                        inner_reverse_assist=True, control_space="image", bottom_gain=1.,
                        track_probability=settings["track_probability"],
                        pigment_model=settings["image_steering"].get("pigment_model"),
                        context_mode="landmarks", marker_seconds=1.5, direction_seconds=3.)
        controller=controller_hash(folder,steering)
        highest=None
        if qualification:
            q=load(qualification)
            if not(q["model_sha256"]==sha(folder/"road.onnx") and q["controller_sha256"]==controller and q["physical"]):
                raise ValueError("Different physical qualification")
            highest=q["highest_contiguous_pass_pwm"]
            if highest is not None and not .40<=highest<=hardware_max:raise ValueError("Invalid passed PWM")
        spec=dict(schema=1,model_sha256=sha(folder/"road.onnx"),controller_sha256=controller,
                  hardware_max_pwm=hardware_max,verified_pwm=highest,default_pwm=.40,steering=steering)
        notebook(folder/"Drive.ipynb","JETANK 외곽선 주행","셀을 실행한 뒤 출발을 누르세요. 속도는 좌우 궤도의 최대 PWM입니다. 정지하면 다음 출발까지 멈춥니다.",
                 "from pathlib import Path\nimport sys\nfrom IPython.display import display\nif 'panel' in globals(): panel.close()\nfolder = Path.cwd().resolve()\nif not (folder/'drive.json').is_file(): raise RuntimeError('JETANK_Drive 폴더에서 여세요.')\nfor name in ('mat_ui','mat_runtime','mat_drive','mat_context','auto_track','image_follow','drive_hardware','road_log','road_clips'):\n    if name in sys.modules and folder not in Path(sys.modules[name].__file__).resolve().parents: raise RuntimeError('이 폴더에서 커널을 재시작하세요.')\nsys.path.insert(0,str(folder))\nfrom mat_ui import Panel\npanel = Panel(folder)\ndisplay(panel.view)")
        spec["files"]={p.name:sha(p) for p in sorted(folder.iterdir())}
        save(folder/"drive.json",spec)
        candidate=Path(tmp)/"upload.zip"
        with ZipFile(candidate,"x",ZIP_DEFLATED) as z:
            for p in sorted(folder.iterdir()):z.write(p,"JETANK_Drive/"+p.name)
        with ZipFile(candidate) as z:
            assert z.testzip() is None
        archive.parent.mkdir(parents=True,exist_ok=True)
        candidate.replace(archive)
        return spec


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("out",type=Path);p.add_argument("name",choices=["steering","student","ensemble"]);p.add_argument("archive",type=Path)
    p.add_argument("--hardware-max",required=True,type=float);p.add_argument("--qualification",type=Path)
    p.add_argument("--feature-library",type=Path,help="Compiled mat_features.c for Linux AArch64")
    a=p.parse_args();print(build(a.out,a.name,a.archive,a.hardware_max,a.qualification,a.feature_library)["controller_sha256"])
