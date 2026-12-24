"""Code-only overlay. No weights, runtime tables or user state."""
import argparse
from pathlib import Path
from shutil import copyfile

ROOT = Path(__file__).resolve().parents[1]
SHARED = {"phase11": ("__init__.py", "field_plan.py", "lap_gates.py", "lap_window.py"),
          "phase12": ("__init__.py", "approach.py", "course.py", "positions.py", "session.py", "mat.py", "wire.py",
                      "turn.py", "optics.py", "lens.json", "fastest.py")}


def overlay(dest, target):
    modules = dict(SHARED)
    if target == "edge":
        modules["phase11"] += ("field_route_choice.py",)
        modules["phase12"] += ("agent.py", "drive.sh", "worker.py", "tracking.py", "probe.py", "check_turn.py",
                               "check_handoff.py")
    elif target == "panel":
        modules["phase12"] += ("bridge.py","observed.json","twin.html","floor.py","observer.py","closure.py",
                               "registration.py")
        modules["panel"] = ("__main__.py", "window.py", "destination.py", "check_destination.py", "mat_view.py",
                            "check_turn.py", "assistant.py", "advice.py", "check_assistant.py", "prepare_qwen.py")
    else:
        raise ValueError("target")
    for package, names in modules.items():
        folder = dest / "agv_system" / package
        folder.mkdir(parents=True, exist_ok=True)
        for name in names:
            source = ROOT / package / name
            if name.endswith(".sh"):
                (folder/name).write_bytes(source.read_text(encoding="utf8").encode("utf8"))
            else:
                copyfile(source, folder/name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=("edge", "panel"))
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    overlay(args.out, args.target)
