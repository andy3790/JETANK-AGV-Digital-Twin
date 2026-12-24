"""Loopback viewer. No operator session, control heartbeat or MQTT credentials."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from threading import Thread
from urllib.parse import urlsplit

from .source import paced, recording


def server(twin, root=None, key="e70c5bbb", three=None, port=0, live=None):
    assets = {"/": "index.html", "/app.js": "app.js", "/scene.js": "scene.js",
              "/style.css": "style.css"}
    files = {k: Path(__file__).with_name(v) for k, v in assets.items()}
    if three:
        for name in ("three.module.js", "three.core.js"):
            module = Path(three) / name
            if not module.is_file():
                raise FileNotFoundError(module)
            files["/" + name] = module

    def run_source(generation, mode):
        try:
            if mode == "live":
                if live:
                    live(twin, generation)
            else:
                paced(twin, generation, recording(root, key, mode == "double"))
        except Exception:
            with twin.lock:
                if generation == twin.generation:
                    twin.last = None
                    twin.bridge = False
                    twin.hold("input_error")
            raise

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def answer(self, data, mime="application/json"):
            self.send_response(200)
            self.send_header("Content-Type", mime + "; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Security-Policy",
                             "default-src 'self'; img-src data:; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.headers.get("Host") != host:
                return self.send_error(403)
            url = urlsplit(self.path)
            if url.path == "/snapshot":
                version = int(url.query) if url.query.isdigit() and len(url.query) < 16 else None
                out = twin.snapshot(version)
                out.update(three=bool(three), recording=bool(root))
                return self.answer(json.dumps(out, allow_nan=False).encode())
            path = files.get(url.path)
            if not path or not path.is_file():
                return self.send_error(404)
            mime = {".html": "text/html", ".css": "text/css", ".js": "text/javascript"}
            self.answer(path.read_bytes(), mime[path.suffix])

        def do_POST(self):
            if (self.headers.get("Host") != host or self.headers.get("Origin") != "http://" + host
                    or self.headers.get("Content-Type") != "application/json"):
                return self.send_error(403)
            try:
                size = int(self.headers["Content-Length"])
                if not 0 < size <= 4096:
                    raise ValueError
                body = json.loads(self.rfile.read(size))
                if self.path == "/source":
                    mode = body["mode"]
                    if mode != "live" and not (root and mode in ("replay", "double")):
                        raise ValueError
                    # Assign the generation before acknowledging the switch.
                    generation = twin.switch(mode)
                    Thread(target=run_source, args=(generation, mode), daemon=True).start()
                elif self.path == "/request":
                    if twin.request(body["stop"], body["context"]) is not True:
                        return self.send_error(409)
                else:
                    return self.send_error(404)
            except (KeyError, ValueError, TypeError, PermissionError):
                return self.send_error(400)
            self.answer(b"{}")

    http = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    host = "127.0.0.1:" + str(http.server_port)
    return http
