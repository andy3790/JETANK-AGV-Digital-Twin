"""Optional, separate Blender course and CPU comparison of two local ONNX models."""
from pathlib import Path
import json
import os
import subprocess
from tempfile import TemporaryDirectory

from virtual_track.launch import find_blender

ROOT = Path(__file__).resolve().parents[1]
SCENES = ("on_track", "heading_error", "obstacle")


def installed():
    try:
        return find_blender()
    except (RuntimeError, OSError):
        return None


def command(exe, output=None):
    mode = ["--background"] if output else ["--gpu-backend", "opengl"]
    return [exe, *mode, "--factory-startup", "--offline-mode", "--disable-autoexec",
            "--python-exit-code", "1", "--python", str(Path(__file__).with_name("course.py")),
            "--", str(ROOT/"virtual_track"), *([str(output)] if output else [])]


def open_course(exe):
    # Interactive Blender is explicitly launched by the user, independent of Qt.
    subprocess.Popen(command(exe), cwd=ROOT/"virtual_track", stdout=subprocess.DEVNULL,
                     stderr=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


def compare(folder, road, combined):
    import cv2
    import numpy as np
    import onnxruntime as ort
    from scripts.check_models import SIGNATURES, compare as check, signature

    def session(path, name):
        config = ort.SessionOptions()
        config.intra_op_num_threads = 2
        runner = ort.InferenceSession(str(path), config, providers=["CPUExecutionProvider"])
        signature(runner, name)
        return runner

    r12, joint = session(road, "road"), session(combined, "combined")
    spec = json.loads((ROOT/SIGNATURES["contract"]).read_bytes())
    motions = np.array([[[c["v"], c["omega"], c["seconds"], .08, 0.]
                         for c in spec["motion"]["candidates"]]], dtype="f")
    pre = SIGNATURES["preprocess"]
    rows = []
    for key in SCENES:
        raw = np.frombuffer((folder/(key+".png")).read_bytes(), dtype=np.uint8)
        image = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        if image is None or image.shape != (224, 224, 3):
            raise ValueError("렌더링한 영상이 224×224가 아닙니다.")
        rgb = image[:, :, ::-1].astype("f")/pre["scale"]
        rgb = (rgb - np.array(pre["mean"], "f"))/np.array(pre["std"], "f")
        inputs = {"image": np.ascontiguousarray(rgb.transpose(2, 0, 1)[None])}
        lines, steering = r12.run(None, inputs)
        other, turn, scores = joint.run(None, dict(inputs, motions=motions))
        if not np.isfinite(scores).all():
            raise ValueError("충돌 헤드 출력이 유효하지 않습니다.")
        rows.append(dict(scene=key, road=float(steering.item()), combined=float(turn.item()),
                         route_delta=check(lines, other, 3e-4, 3e-4),
                         steering_delta=check(steering, turn, 1e-5)))
    return rows


def main():
    import argparse
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--road", type=Path)
    cli.add_argument("--combined", type=Path)
    args = cli.parse_args()
    exe = installed()
    if not exe:
        cli.error("Blender를 설치하거나 PJT8_BLENDER를 지정하세요.")
    if not args.road and not args.combined:
        return open_course(exe)
    if not all(p and p.is_file() for p in (args.road, args.combined)):
        cli.error("road.onnx와 combined.onnx 두 파일이 필요합니다.")
    import importlib.util
    if not importlib.util.find_spec("onnxruntime"):
        cli.error("requirements/r12-check.txt 환경이 필요합니다.")
    with TemporaryDirectory(prefix="jetank-course-") as work:
        subprocess.run(command(exe, work), cwd=ROOT/"virtual_track", check=True, timeout=300)
        print(json.dumps(compare(Path(work), args.road, args.combined), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
