"""Start a local notebook with the same Python that owns torch/torchvision."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
# Native Jupyter dependencies (rpds, pyzmq, etc.) are interpreter-specific.
# A copied Python 3.11 cache must never shadow the current Python 3.12 runtime.
RUNTIME_TAG = "{}-{}-{}".format(sys.implementation.cache_tag, sys.platform, 64 if sys.maxsize > 2**32 else 32)
RUNTIME = ROOT / ".notebook_runtime" / RUNTIME_TAG
STATE = ROOT / ".notebook_state"


def notebook_environment():
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(RUNTIME), str(ROOT), env.get("PYTHONPATH")]))
    for key, leaf in (("JUPYTER_CONFIG_DIR", "config"), ("JUPYTER_DATA_DIR", "data"),
                      ("JUPYTER_RUNTIME_DIR", "runtime"), ("IPYTHONDIR", "ipython")):
        target = STATE / leaf
        target.mkdir(parents=True, exist_ok=True)
        env[key] = str(target)
    env["JUPYTER_PATH"] = str(RUNTIME / "share" / "jupyter")
    env["JUPYTERLAB_DIR"] = str(RUNTIME / "share" / "jupyter" / "lab")
    env["JUPYTER_CONFIG_PATH"] = str(RUNTIME / "etc" / "jupyter")
    env["JUPYTER_PREFER_ENV_PATH"] = "0"
    kernel = STATE / "data" / "kernels" / "jetank"
    kernel.mkdir(parents=True, exist_ok=True)
    (kernel / "kernel.json").write_text(json.dumps({
        "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
        "display_name": "JETANK (PC training)", "language": "python",
        "env": {"PYTHONPATH": env["PYTHONPATH"]},
    }, indent=2), encoding="utf-8")
    return env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setup-only", action="store_true")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    if not all(importlib.util.find_spec(name) for name in ("torch", "torchvision", "numpy", "PIL", "onnx", "onnxruntime")):
        print("ML dependencies are missing. From this folder run:\n"
              "  python -m venv .venv\n"
              "  .venv\\Scripts\\python -m pip install -r requirements-pc.txt\n"
              "Then run Start Training.cmd again.")
        return 1
    env = notebook_environment()
    if not (RUNTIME / "jetank-runtime-ready.json").exists():
        print("Installing Jupyter in the local .notebook_runtime folder (first launch only).", flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "--no-input", "--no-warn-script-location",
                        "--upgrade", "--target", str(RUNTIME), "-r", str(ROOT / "requirements-notebook.txt")], check=True)
        subprocess.run([sys.executable, "-c", "import jupyterlab, ipykernel, nbclient"], env=env, check=True)
        (RUNTIME / "jetank-runtime-ready.json").write_text(json.dumps({"python": sys.executable, "runtime_tag": RUNTIME_TAG}), encoding="utf-8")
    if args.setup_only:
        print("JETANK notebook environment ready: " + sys.executable)
        return 0
    command = [sys.executable, "-m", "jupyterlab", "--ServerApp.ip=127.0.0.1",
               "--ServerApp.root_dir=" + str(ROOT),
               "--LabApp.default_url=/lab/tree/notebooks/Jetank_Training.ipynb"]
    if args.no_browser:
        command.append("--no-browser")
    print("Open notebooks/Jetank_Training.ipynb. Stop this local server with Ctrl+C.", flush=True)
    return subprocess.call(command, cwd=ROOT, env=env)


if __name__ == "__main__":
    raise SystemExit(main())
