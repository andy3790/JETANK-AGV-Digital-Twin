"""Create a new Windows PC environment. Never install into the calling Python."""
import argparse
from pathlib import Path
import subprocess
import sys
import venv

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--venv", type=Path, default=ROOT / ".venv-pc")
    parser.add_argument("--wheels", type=Path, help="offline wheel directory")
    parser.add_argument("--test", action="store_true", help="also install pytest")
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 12) or sys.platform != "win32" or sys.maxsize <= 2**32:
        parser.error("use Windows x64 Python 3.12")
    target = args.venv.expanduser().absolute()
    options = []
    if args.wheels:
        options = ["--no-index", "--find-links", str(args.wheels.resolve(strict=True))]
    if target.exists() or target.is_symlink():
        parser.error("choose a new directory or reuse the existing interpreter without setup")
    req = ROOT / "requirements" / ("pc-test.txt" if args.test else "pc.txt")
    target.mkdir(parents=True, exist_ok=False)
    venv.EnvBuilder(with_pip=True).create(str(target))
    exe = str(target / "Scripts" / "python.exe")
    pip = [exe, "-I", "-m", "pip", "--isolated", "--disable-pip-version-check"]
    subprocess.run(pip + ["install", "--only-binary=:all:", *options, "-r", str(req)], check=True)
    subprocess.run(pip + ["check"], check=True)
    subprocess.run([exe, "-I", "-B", str(ROOT / "scripts" / "jetank.py")], check=True)
    print("Ready", exe)


if __name__ == "__main__":
    main()
