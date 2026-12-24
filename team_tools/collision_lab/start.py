"""Create the isolated Windows environment on first launch and start authenticated JupyterLab."""
import json
import os
from pathlib import Path
import subprocess
import sys

LIB = Path(__file__).resolve().parent
ROOT = LIB.parent
PYTHON = LIB / ".venv/Scripts/python.exe"


def start(python, env):
    state = LIB / ".jupyter"
    for key, leaf in (("JUPYTER_CONFIG_DIR","config"),("JUPYTER_DATA_DIR","data"),
                      ("JUPYTER_RUNTIME_DIR","runtime"),("IPYTHONDIR","ipython")):
        folder = state / leaf
        folder.mkdir(parents=True, exist_ok=True)
        env[key] = str(folder)
    kernel = state / "data/kernels/jetank-lab"
    kernel.mkdir(parents=True, exist_ok=True)
    (kernel/"kernel.json").write_text(json.dumps(dict(argv=[str(python),"-m","ipykernel_launcher","-f","{connection_file}"],
        display_name="JETANK Collision Lab", language="python")),encoding="utf8")
    return subprocess.call([str(python),"-m","jupyterlab","--ServerApp.ip=127.0.0.1",
                            "--ServerApp.root_dir="+str(ROOT),"--LabApp.default_url=/lab/tree/Collision_Lab.ipynb"],
                           cwd=ROOT, env=env)


def main():
    if sys.version_info[:2] not in ((3,11),(3,12)) or sys.maxsize < 2**32:
        raise SystemExit("64비트 Python 3.11 또는 3.12를 설치하세요.")
    env = dict(os.environ, PYTHONUTF8="1", PYTHONNOUSERSITE="1")
    for key in ("PYTHONPATH","PYTHONHOME","JUPYTER_PATH","JUPYTERLAB_DIR","JUPYTER_CONFIG_PATH"):
        env.pop(key,None)
    if not PYTHON.exists():
        print("전용 Python 환경을 만듭니다.", flush=True)
        subprocess.check_call([sys.executable,"-I","-m","venv",str(LIB/".venv")],env=env)
    marker = LIB/".venv/installed.txt"
    if not marker.exists():
        print("최초 한 번만 설치합니다. 인터넷 연결이 필요합니다.")
        print("아래 선택은 학습용입니다. Blender의 GPU 렌더링은 노트북에서 별도로 자동 선택합니다.")
        mode = input("Enter = CPU 기본 설치  /  2 = NVIDIA CUDA 12.8 설치  > ").strip()
        build = "cu128" if mode == "2" else "cpu"
        pip = [str(PYTHON),"-m","pip","install","--disable-pip-version-check","--no-input"]
        subprocess.check_call(pip+["torch==2.10.0","torchvision==0.25.0","--index-url",
                                   "https://download.pytorch.org/whl/"+build],env=env)
        subprocess.check_call(pip+["-r",str(LIB/"requirements.txt")],env=env)
        subprocess.check_call([str(PYTHON),"-c","import torch,torchvision,onnxruntime,jupyterlab,ipywidgets,ipykernel"],env=env)
        marker.write_text(build)
    # Kits upgraded in place may already have the original installation marker.
    if subprocess.call([str(PYTHON),"-c","import cv2"],env=env,stderr=subprocess.DEVNULL):
        subprocess.check_call([str(PYTHON),"-m","pip","install","--disable-pip-version-check",
                               "--no-input","opencv-python-headless==4.10.0.84"],env=env)
    if "--setup-only" in sys.argv:
        return 0
    print("노트북에서 Shift + Enter로 실행하세요. 사용 중에는 이 창을 열어 두세요.", flush=True)
    return start(PYTHON, env)


if __name__ == "__main__":
    raise SystemExit(main())
