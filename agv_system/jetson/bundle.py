"""Build a small, motor-free Jetson directory from the working tree and an R12 export."""
import argparse
import ast
import gzip
from itertools import islice
import json
from pathlib import Path
from shutil import copyfile
from zipfile import ZipFile

from agv_system.edge.rejoin import read_profile

ROOT = Path(__file__).resolve().parents[1]
MODULES = {
    "control": ("__init__", "api", "machine", "protocol"),
    "edge": ("__init__", "demo", "frames", "motor", "rejoin", "service"),
    "video": ("__init__", "stream", "display"),
    "jetson": ("__main__", "runtime", "compat"),
}


def compatible(source, module):
    """Render annotations as strings for Nano's Python 3.6 at packaging time."""
    tree = ast.parse(source)
    for node in ast.walk(tree):
        for key in ("annotation", "returns"):
            expr = getattr(node, key, None)
            if expr is not None:
                setattr(node, key, ast.Constant(ast.unparse(expr)))
        if (module == "control/api" and isinstance(node, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == "Input" for t in node.targets)):
            # Only used for Controller.step's annotation.
            node.value = ast.Constant(ast.unparse(node.value))
    text = ast.unparse(tree)
    substitutions = {
        "control/api": [
            ("from enum import StrEnum", "from agv_system.jetson.compat import StrEnum"),
            ("from typing import Literal", "from typing_extensions import Literal"),
            ("from dataclasses import dataclass", "from agv_system.jetson.compat import dataclass"),
        ],
        "edge/service": [
            ("from time import monotonic_ns", "from agv_system.jetson.compat import monotonic_ns, shutdown"),
            ("from typing import Callable, Protocol",
             "from typing import Callable\nfrom typing_extensions import Protocol"),
            ("self._pool.shutdown(wait=False, cancel_futures=True)",
             "shutdown(self._pool, self._future)"),
        ],
        "edge/demo": [("from queue import SimpleQueue", "from queue import Queue as SimpleQueue")],
    }
    for old, new in substitutions.get(module, ()):
        if text.count(old) != 1:
            raise ValueError("review Jetson compatibility for " + module + ": " + old)
        text = text.replace(old, new)
    ast.parse(text, feature_version=(3, 6))
    return text + "\n"


def hardware_source(runtime):
    """Select only inference and image acquisition. Never ship the robot/servo entry points."""
    tree = ast.parse((runtime / "drive_hardware.py").read_text(encoding="utf8"))
    definitions = {node.name: node for node in tree.body
                   if isinstance(node, (ast.ClassDef, ast.FunctionDef))}
    header = ("import ctypes, time, weakref\nfrom ctypes.util import find_library\n"
              "from agv_system.jetson.runtime import pull_sample\n"
              "import numpy as np\nfrom agv_system.edge.rejoin import MEAN, STD\n")
    # The Jetson GI signal holds the interpreter during a blocking emit.
    # Preserve the original timestamp and pixel conversion after the pull.
    pulls = [n for n in ast.walk(definitions["Camera"]) if isinstance(n, ast.Assign)
             and any(isinstance(t, ast.Name) and t.id == "sample" for t in n.targets)]
    if len(pulls) != 1 or "try-pull-sample" not in ast.unparse(pulls[0].value):
        raise ValueError("review R12 camera adapter")
    pulls[0].value = ast.parse("pull_sample(self.sink)", mode="eval").body
    text = header + "\n\n".join(ast.unparse(definitions[name])
                                for name in ("_build_core", "MaskRunner", "Camera"))
    ast.parse(text, feature_version=(3, 6))
    return text + "\n"


def add_clip(runtime, out, session_id, count, name):
    # No labels are available to the policy. Recorded PWM is read only for scoring.
    session = runtime.parent / "sessions" / session_id
    rows = []
    with gzip.open(next(session.glob("*.jsonl.gz")), "rt", encoding="utf-8-sig") as log, \
            ZipFile(next(session.glob("*.clips.zip"))) as z, ZipFile(out / name, "x") as target:
        events = (r for r in map(json.loads, log) if r["kind"] == "frame")
        for row in islice(events, count):
            name = "frames/%08d.png" % row["frame"]
            target.writestr(name, z.read(name))
            rows.append({k: row[k] for k in ("frame", "capture_mono_s", "camera_pts_ns",
                                              "control_mono_s", "command_sent_mono_s",
                                              "slider_pwm", "command_pwm")})
        if len(rows) != count:
            raise ValueError("short R12 recording")
        target.writestr("timing.json", json.dumps(rows))


def build(runtime, out):
    out.mkdir(parents=True, exist_ok=False)
    for folder, names in MODULES.items():
        dest = out / "agv_system" / folder
        dest.mkdir(parents=True)
        for name in names:
            path = ROOT / folder / (name + ".py")
            text = compatible(path.read_text(encoding="utf8"), folder + "/" + name)
            (dest / path.name).write_text(text, encoding="utf8")
    (out / "agv_system/jetson/vision.py").write_text(hardware_source(runtime), encoding="utf8")
    src = out / "team_tools/jetson_upload"
    src.mkdir(parents=True)
    for name in ("mat_drive.py", "mat_context.py", "auto_track.py", "image_follow.py", "mat_features.so"):
        copyfile(runtime / name, src / name)
    for name in ("road.onnx", "reference.npz"):
        copyfile(runtime / name, out / name)
    (out / "drive.json").write_text(json.dumps(dict(schema=1, steering=read_profile(runtime))),
                                   encoding="utf8")
    add_clip(runtime, out, "f28c3539", 36, "clip.zip")
    add_clip(runtime, out, "e70c5bbb", 5, "expired.zip")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    build(args.runtime, args.out)
