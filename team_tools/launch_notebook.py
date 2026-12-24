"""Open the selected role notebook using a local authenticated Jupyter server."""
import argparse
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "mobilenetv2_tools"))
from open_notebook import notebook_environment, RUNTIME, RUNTIME_TAG


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", nargs="?", choices=("collision", "road", "integration", "simulator", "jetank", "maintenance"))
    parser.add_argument("--setup-only", action="store_true")
    args = parser.parse_args()
    profile = ROOT / "package_profile.json"
    role = args.role or (json.loads(profile.read_text(encoding="utf-8"))["role"] if profile.exists() else "maintenance")
    names = dict(collision="Collision_Head", road="Road_Head", integration="Integration", simulator="Data_Collection", jetank="Jetank_Test", maintenance="Data_Collection")
    env = notebook_environment()
    if not (RUNTIME / "jetank-runtime-ready.json").exists():
        subprocess.run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "--no-input", "--no-warn-script-location",
                        "--target", str(RUNTIME), "-r", str(ROOT / "mobilenetv2_tools/requirements-notebook.txt")], check=True)
        subprocess.run([sys.executable, "-c", "import jupyterlab, ipykernel, nbclient"], env=env, check=True)
        (RUNTIME / "jetank-runtime-ready.json").write_text(json.dumps({"runtime_tag": RUNTIME_TAG}), encoding="utf-8")
    if args.setup_only:
        return 0
    return subprocess.call([sys.executable, "-m", "jupyterlab", "--ServerApp.ip=127.0.0.1", "--ServerApp.root_dir="+str(ROOT),
                            "--LabApp.default_url=/lab/tree/team_tools/notebooks/"+names[role]+".ipynb"], cwd=ROOT, env=env)


if __name__ == "__main__":
    raise SystemExit(main())
