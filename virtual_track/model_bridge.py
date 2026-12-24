"""One outstanding inference request; pipe I/O never touches Blender data."""
import base64
import json
import math
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def default_model():
    models = list((ROOT.parent / "mobilenetv2_tools/runs").glob("*/export/jetank.onnx"))
    return str(max(models, key=lambda p: p.stat().st_mtime)) if models else ""


def find_python(explicit=None):
    selected = explicit or os.environ.get("JETANK_SIM_PYTHON")
    if selected:
        path = Path(selected).expanduser()
        found = str(path.resolve()) if path.is_file() else shutil.which(selected)
        if found:
            return found
        raise FileNotFoundError("Inference Python not found: " + selected)
    for path in (ROOT.parent / ".venv/Scripts/python.exe", ROOT.parent / ".venv/bin/python",
                 ROOT.parent / ".runtime/sim/Scripts/python.exe", ROOT.parent / ".runtime/sim/bin/python",
                 ROOT.parent / "mobilenetv2_tools/.venv/Scripts/python.exe", ROOT.parent / "mobilenetv2_tools/.venv/bin/python"):
        if path.is_file():
            return str(path)
    found = shutil.which("python")
    if found:
        return found
    raise RuntimeError("Create .runtime/sim using requirements-sim.txt, or select inference Python")


class ModelBridge:
    def __init__(self, model, python=None, timeout=60., *, road_dt=None):
        self.timeout = timeout
        self.pending = "startup"
        self.sent_at = time.monotonic()
        self.next_id = 0
        self.messages = queue.Queue(maxsize=2)
        self.closed = False
        executable = find_python(python)
        self.stderr = tempfile.TemporaryFile(mode="w+b")
        try:
            self.process = subprocess.Popen([executable, "-u", "-B", str(ROOT / "inference_worker.py"), str(Path(model).resolve()),
                                             *(["--road-dt", str(road_dt)] if road_dt is not None else [])],
                                            cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.stderr,
                                            text=True, encoding="utf-8", bufsize=1,
                                            env=dict(os.environ, PYTHONUTF8="1", PYTHONNOUSERSITE="1"),
                                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except Exception:
            self.stderr.close()
            raise
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()

    def _read(self):
        try:
            for line in self.process.stdout:
                message = json.loads(line)
                self.messages.put_nowait(message)
        except Exception as exc:
            try:
                self.messages.put_nowait({"type": "error", "error": str(exc)})
            except queue.Full:
                pass

    def poll(self):
        if self.closed:
            raise RuntimeError("Inference process is closed")
        try:
            message = self.messages.get_nowait()
        except queue.Empty:
            if self.pending is not None and time.monotonic() - self.sent_at > self.timeout:
                raise TimeoutError("Model inference timed out")
            if self.process.poll() is not None:
                self.reader.join(timeout=.1)
                if not self.messages.empty():
                    return self.poll()
                self.stderr.seek(0)
                raise RuntimeError("Inference worker exited: " + self.stderr.read().decode("utf-8", errors="replace")[-1500:])
            return None
        if message.get("type") == "error":
            raise RuntimeError(message["error"])
        if self.pending == "startup":
            if message.get("type") != "ready" or message.get("protocol") != 1:
                raise RuntimeError("Invalid inference handshake")
            self.spec = message["contract"]
        elif message.get("type") != "prediction" or message.get("id") != self.pending:
            raise RuntimeError("Prediction does not match the pending image")
        self.pending = None
        return message

    def submit(self, rgb, ego_state=None):
        if self.closed or self.pending is not None:
            raise RuntimeError("An inference request is already pending or closed")
        if rgb.shape != (224, 224, 3) or str(rgb.dtype) != "uint8":
            raise ValueError("Expected uint8 224x224 RGB")
        motion_model = "motion" in self.spec
        if motion_model:
            if (not isinstance(ego_state, (list, tuple)) or len(ego_state) != 2
                    or any(not isinstance(v, (int, float)) or not math.isfinite(v) for v in ego_state)):
                raise ValueError("Motion model requires explicit ego velocity")
        self.pending = self.next_id
        self.next_id += 1
        self.sent_at = time.monotonic()
        # Only RGB and ego velocity cross the boundary. No obstacle, depth,
        # route, global pose or ground-truth labels are sent to inference.
        request = {"id": self.pending, "rgb": base64.b64encode(rgb.tobytes()).decode("ascii")}
        if motion_model:
            request["ego_state"] = list(ego_state)
        self.process.stdin.write(json.dumps(request, allow_nan=False) + "\n")
        self.process.stdin.flush()

    def wait(self):
        while True:
            message = self.poll()
            if message is not None:
                return message
            time.sleep(.005)

    def close(self):
        if self.closed:
            return
        self.closed = True
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=3)
        self.reader.join(timeout=1)
        self.process.stdin.close()
        self.process.stdout.close()
        self.stderr.close()
