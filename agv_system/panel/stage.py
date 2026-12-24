"""Build small project-only overlays for the two 9B endpoints."""
import argparse
from pathlib import Path
from shutil import copyfile
import tarfile

from agv_system.jetson.bundle import ROOT, MODULES, compatible, hardware_source

EXTRA = {
    "edge": ("session_io",),
    "storage": ("_database", "_wire", "_spool", "agv"),
    "transport": ("contract", "edge", "history"),
    "jetson": ("bridge", "link"),
    "console": ("pwm",),
}


def launcher(name, dest):
    source = ROOT / "panel" / name
    (dest / name).write_bytes(source.read_text(encoding="utf8").encode("utf8"))


def edge_code(dest):
    project = dest / "agv_system"
    for packages in (MODULES, EXTRA):
        for dirname, modules in packages.items():
            folder = project / dirname
            folder.mkdir(parents=True, exist_ok=True)
            for name in modules:
                source = (ROOT / dirname / (name + ".py")).read_text(encoding="utf8")
                source = source.replace("from queue import Empty, SimpleQueue",
                                        "from queue import Empty, Queue as SimpleQueue")
                source = source.replace("self.topic.removeprefix(PREFIX)", "self.topic[len(PREFIX):]")
                source = source.replace("identifier(event.event_id).removeprefix(prefix)",
                                        "identifier(event.event_id)[len(prefix):]")
                for key in ("number", "suffix"):
                    source = source.replace(key + ".isascii()", "all(ord(ch)<128 for ch in " + key + ")")
                source = source.replace("sqlite3.connect(path,", "sqlite3.connect(str(path),")
                if "missing_ok=True" in source:
                    source = "from agv_system.panel.compat import unlink_optional\n" + source
                    source = source.replace("temp.unlink(missing_ok=True)", "unlink_optional(temp)")
                    source = source.replace('(self.files / (key + ".blob")).unlink(missing_ok=True)',
                                            'unlink_optional(self.files / (key + ".blob"))')
                text = compatible(source, dirname + "/" + name)
                (folder / (name + ".py")).write_text(text, encoding="utf8")
    (project / "panel").mkdir(exist_ok=True)
    copyfile(ROOT / "panel/compat.py", project / "panel/compat.py")
    (project / "storage/__init__.py").write_text(
        "from .agv import AGVStore\nfrom ._database import StorageError\n", encoding="utf8")
    launcher("start_edge.sh", dest)


def field_overlay(dest):
    """Explicit onsite overlay only. The normal Jetson bundle omits the driver."""
    source = (ROOT / "jetson/field_pad.py").read_text(encoding="utf8")
    path = dest / "agv_system/jetson/field_pad.py"
    path.write_text(compatible(source, "jetson/field_pad"), encoding="utf8")
    launcher("start_field.sh", dest)


def jetson(dest, runtime, paho):
    edge_code(dest)
    project = dest / "agv_system"
    (project / "jetson/vision.py").write_text(hardware_source(runtime), encoding="utf8")
    src = dest / "team_tools/jetson_upload"
    src.mkdir(parents=True, exist_ok=True)
    for name in ("mat_drive.py", "mat_context.py", "auto_track.py", "image_follow.py", "mat_features.so"):
        copyfile(runtime / name, src / name)
    with tarfile.open(paho) as package:
        for info in package:
            rel = Path(info.name).relative_to("paho-mqtt-1.6.1")
            if not info.isfile() or ".." in rel.parts:
                continue
            if rel.parts[:2] == ("src", "paho") and rel.suffix == ".py":
                target = dest / rel.relative_to("src")
            elif rel.name in {"LICENSE.txt", "notice.html", "edl-v10"}:
                target = dest / "paho" / rel.name
            else:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(package.extractfile(info).read())
    copyfile(ROOT / "phase10/watch.py", dest / "phase10_watch.py")


def pi(dest):
    from agv_system.phase12.stage import overlay
    overlay(dest, "panel")
    for dirname in ("edge", "control", "console", "transport", "storage", "video", "panel", "panel_preview", "phase10"):
        folder = dest / "agv_system" / dirname
        folder.mkdir(parents=True, exist_ok=True)
        for path in (ROOT / dirname).iterdir():
            if dirname == "panel_preview" and path.stem not in {"__init__", "model", "console", "paint"}:
                continue
            if (path.suffix in {".py", ".css", ".js", ".html"} and not path.name.startswith("test")
                    and (path.stem != "isolated" or dirname == "phase10")
                    and path.stem not in {"stage", "compat", "replay", "replay_check"}):
                copyfile(path, folder / path.name)
    launcher("start_panel.sh", dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--runtime", type=Path)
    parser.add_argument("--field-overlay", action="store_true",
                        help="stage the explicit supervised Jetson launcher and motor worker")
    args = parser.parse_args()
    if args.field_overlay:
        edge_code(args.out / "edge9b")
        field_overlay(args.out / "edge9b")
    elif args.runtime:
        jetson(args.out / "edge9b", args.runtime, args.out / "paho-mqtt-1.6.1.tar.gz")
    else:
        pi(args.out / "panel9b")
