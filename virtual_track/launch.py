"""Standard-Python launcher. Uses Blender's bundled Python/numpy; no pip install."""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def find_blender(explicit=None):
    if explicit:
        path = Path(explicit)
        if not path.is_file():
            raise FileNotFoundError(path)
        return str(path)
    if os.environ.get("PJT8_BLENDER"):
        return find_blender(os.environ["PJT8_BLENDER"])
    executable = shutil.which("blender")
    if executable:
        return executable
    program_files = os.getenv("ProgramFiles")
    candidates = sorted((Path(program_files) / "Blender Foundation").glob(
        "Blender */blender.exe"), reverse=True) if program_files else []
    if candidates:
        return str(candidates[0])
    mac = Path("/Applications/Blender.app/Contents/MacOS/Blender")
    if mac.exists():
        return str(mac)
    raise RuntimeError("Blender with bundled numpy and OpenImageIO is required (tested 5.3). Set PJT8_BLENDER to its executable.")


def main():
    parser = argparse.ArgumentParser(description="Open the 3D track or collect a dataset using Blender")
    parser.add_argument("command",choices=["open","build","collect","validate","evaluate"])
    parser.add_argument("--blender")
    args,rest = parser.parse_known_args()
    if args.command == "validate":
        return subprocess.call([sys.executable,str(ROOT/"validate_dataset.py"),*rest],cwd=ROOT)
    blender = find_blender(args.blender)
    if args.command == "evaluate":
        # Preserve the caller's working directory when Blender runs from ROOT.
        for index, value in enumerate(rest[:-1]):
            if value in ("--model", "--config", "--output"):
                rest[index + 1] = str(Path(rest[index + 1]).expanduser().resolve())
            elif value == "--inference-python" and Path(rest[index + 1]).is_file():
                rest[index + 1] = str(Path(rest[index + 1]).resolve())
        command = [blender,"--background","--factory-startup","--python-exit-code","1","--python",str(ROOT/"evaluate_model.py"),"--",*rest]
        return subprocess.call(command,cwd=ROOT)
    if args.command == "open":
        scene = ROOT/"scene"/"pjt8_track.blend"
        if not scene.exists():
            code = subprocess.call([blender,"--background","--factory-startup","--python-exit-code","1","--python",str(ROOT/"collect.py"),"--","build"],cwd=ROOT)
            if code:
                return code
        # Blender 5.3 Vulkan offscreen crashed in VKContext::swap_buffer_draw_handler
        # on this PC. Select OpenGL for this process only; do not change preferences.
        command = [blender,"--gpu-backend","opengl",str(scene),"--python",str(ROOT/"panel.py")]
        # This is the explicitly requested interactive 3D editor window.
        with (ROOT/"scene"/"interactive.log").open("w",encoding="utf-8") as log:
            subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
                             creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        return 0
    command = [blender,"--background","--factory-startup","--python-exit-code","1","--python",str(ROOT/"collect.py"),"--",args.command,*rest]
    return subprocess.call(command,cwd=ROOT)


if __name__ == "__main__":
    raise SystemExit(main())
