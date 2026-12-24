"""Run the offline Windows checks from the repository's PC test environment."""
import argparse
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
SUITES = {
    # SQLite fsync tests can take several minutes. Give them a separate CI job.
    "storage": ("agv_system/storage",),
    "core": (
        "tests", "demo", "agv_system", "virtual_track/reconstruction",
        "--ignore=agv_system/storage", "--ignore=agv_system/collision",
    ),
    # These historical simulator tests change the module search path.
    "track": ("virtual_track/tests",),
}


def environment():
    env = {key: val for key, val in os.environ.items()
           if not key.upper().startswith(("JETANK_", "AGV_", "PYTHON", "PYTEST_"))}
    for key in ("GOOGLE_APPLICATION_CREDENTIALS", "LLAMA_MODEL_PATH",
                "QT_PLUGIN_PATH", "QML2_IMPORT_PATH", "VIRTUAL_ENV"):
        env.pop(key, None)
    env.update(
        PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1",
        PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", QT_QPA_PLATFORM="offscreen",
        JETANK_7C=str(ROOT), OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="",
    )
    return env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=tuple(SUITES))
    args = parser.parse_args()
    env = environment()

    def run(*command):
        print("Running", *command, flush=True)
        subprocess.run([sys.executable, "-B", "-X", "utf8", *command],
                       cwd=ROOT, env=env, check=True)

    for group in ([args.suite] if args.suite else SUITES):
        if group == "core":
            run("-I", "scripts/jetank.py")
            run("-I", "scripts/check_pc.py")
            # The panel imports the default scene during test collection.
            # Prepare it first so Qt tests are not silently skipped on a clean PC.
            run("-c", "from demo.playback import DEFAULT, prepare; prepare(DEFAULT)")
        run("-m", "pytest", "-p", "no:cacheprovider", "-q", "-rs",
            "--durations=5", *SUITES[group])


if __name__ == "__main__":
    main()
