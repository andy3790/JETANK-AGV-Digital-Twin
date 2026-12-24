"""Local configuration check and explicit launchers. Compatible with Python 3.6."""
import argparse
import ipaddress
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
ACTIONS = {"preview": "pc", "replay": "pc", "panel": "rpi", "edge": "jetson"}
PATHS = {"preview_data", "recordings", "three_dir", "controller_root", "python",
         "store", "firebase_key", "qwen_gguf", "agv_root"}


def unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate configuration key")
        result[key] = value
    return result


def read(path):
    with path.open(encoding="utf-8-sig") as stream:
        value = json.load(stream, object_pairs_hook=unique)
    if not isinstance(value, dict):
        raise ValueError("expected a JSON object")
    return value


def load(path):
    path = Path(path).expanduser().resolve()
    data = read(path)
    target = data.get("target")
    if target not in ("pc", "rpi", "jetson"):
        raise ValueError("unknown target")
    # Examples define the supported keys and types, never launch defaults.
    schema = read(CONFIGS / (target + ".example.json"))
    if data.keys() != schema.keys():
        raise ValueError("configuration keys differ from the target example")
    for key, value in data.items():
        if type(value) is not type(schema[key]):
            raise ValueError("invalid type for " + key)
        if isinstance(value, str) and (value.strip() != value or any(ord(c) < 32 for c in value)):
            raise ValueError("invalid characters in " + key)
        if key.endswith("port") and not 1 <= value <= 65535:
            raise ValueError("invalid " + key)
        if key in ("broker", "agv_ip") and value:
            try:
                addr = ipaddress.IPv4Address(value)
            except ValueError:
                raise ValueError("expected IPv4 for " + key) from None
            if addr.is_unspecified or addr.is_multicast or int(addr) == 0xffffffff:
                raise ValueError("expected a unicast address for " + key)
        if key in PATHS and value:
            data[key] = str((path.parent / Path(value).expanduser()).resolve())
    if target == "rpi":
        if not all(data[k] for k in ("controller_root", "python", "store", "broker")):
            raise ValueError("controller_root, python, store and broker are required")
        if data["firebase"] and not data["firebase_key"]:
            raise ValueError("firebase_key required when firebase is enabled")
    if target == "jetson":
        mount = PurePosixPath(data["container_root"])
        if not data["agv_root"] or not mount.is_absolute() or not mount.name or ".." in mount.parts:
            raise ValueError("invalid host or container root")
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", data["container"]):
            raise ValueError("invalid container name")
    return data


def require_file(value, field):
    if not value or not Path(value).is_file():
        raise ValueError("missing file for " + field)
    return str(value)


def launch(action, data):
    """Build argv, working directory and child-only environment. No I/O to devices."""
    if data["target"] != ACTIONS[action]:
        raise ValueError("wrong target for " + action)
    env = os.environ.copy()
    for k in ("JETANK_FIRESTORE", "JETANK_FIREBASE_KEY", "LLAMA_MODEL_PATH",
              "JETANK_TWIN", "JETANK_UI2", "JETANK_DESTINATION", "JETANK_CV_DIR", "PYTHONPATH"):
        env.pop(k, None)
    if action in ("preview", "replay"):
        command = [sys.executable, "-B", "-m"]
        if action == "preview":
            folder = data["preview_data"]
            if not folder:
                raise ValueError("set preview_data")
            if not (Path(folder) / "synthetic-scene.json").is_file():
                require_file(Path(folder) / "align22bcw-closure.json", "preview_data")
            env["JETANK_PREVIEW_DATA"] = folder
            command += ["agv_system.panel_preview"]
        else:
            folder = data["recordings"]
            if not folder:
                raise ValueError("set recordings to an external handoff directory")
            require_file(Path(folder) / "index.json", "recordings")
            command += ["agv_system.phase12.pc", "--root", folder, "--port", str(data["port"])]
            if data["three_dir"]:
                for filename in ("three.module.js", "three.core.js"):
                    require_file(Path(data["three_dir"]) / filename, "three_dir")
                command += ["--three", data["three_dir"]]
        return command, ROOT, env

    if env.get("JETANK_FIELD_SESSION"):
        raise ValueError("paired field operation requires its separate onsite launcher")
    env.update(JETANK_BROKER_PORT=str(data["broker_port"]), JETANK_VIDEO_PORT=str(data["video_port"]))
    if action == "panel":
        if not data["agv_ip"]:
            raise ValueError("set agv_ip to the camera endpoint")
        work = Path(data["controller_root"]) / "panel9b"
        script = require_file(work / "start_panel.sh", "staged panel launcher")
        env.update(JETANK_CONTROLLER_ROOT=data["controller_root"], JETANK_STORE=data["store"],
                   JETANK_PANEL_PYTHON=require_file(data["python"], "python"),
                   JETANK_BROKER=data["broker"], JETANK_PORT=str(data["panel_port"]),
                   JETANK_FIRESTORE="0", JETANK_UI2="1")
        if data["firebase"]:
            env.update(JETANK_FIRESTORE="1",
                       JETANK_FIREBASE_KEY=require_file(data["firebase_key"], "firebase_key"))
        if data["qwen_gguf"]:
            env["LLAMA_MODEL_PATH"] = require_file(data["qwen_gguf"], "qwen_gguf")
        return ["sh", script, data["agv_ip"]], work, env
    if not data["broker"]:
        raise ValueError("set broker to the Raspberry Pi address")
    work = Path(data["agv_root"]) / "edge9b"
    script = require_file(work / "start_edge.sh", "staged mock launcher")
    env.update(JETANK_AGV_ROOT=data["agv_root"], JETANK_CONTAINER_ROOT=data["container_root"],
               JETANK_CONTAINER=data["container"])
    return ["sh", script, "start", data["broker"]], work, env


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", nargs="?", choices=["check"] + sorted(ACTIONS), default="check")
    parser.add_argument("--config", type=Path, default=CONFIGS / "pc.example.json")
    args = parser.parse_args(argv)
    try:
        data = load(args.config)
        if args.action == "check":
            print("Configuration OK ({}) - schema only, nothing started".format(data["target"]))
            return 0
        cmd, folder, env = launch(args.action, data)
        return subprocess.call(cmd, cwd=str(folder), env=env)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
