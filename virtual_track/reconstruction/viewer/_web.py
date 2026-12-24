"""Single-viewer HTTP UI, available only on the machine running replay."""

import base64
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path

import cv2

from ._viewer import finite


_ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/viewer.css": ("viewer.css", "text/css; charset=utf-8"),
    "/viewer.js": ("viewer.js", "text/javascript; charset=utf-8"),
}


def make_server(controller, port=0, *, mock=False):
    assets = {route: ((Path(__file__).parent / filename).read_bytes(), content_type)
              for route, (filename, content_type) in _ASSETS.items()}

    class Handler(BaseHTTPRequestHandler):
        def _send(self, data, content_type, status=200):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'none'; script-src 'self'; "
                             "style-src 'self'; img-src data:; connect-src 'self'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(data)

        def _json(self, payload, status=200):
            self._send(json.dumps(payload, ensure_ascii=True).encode("ascii"),
                       "application/json", status)

        def _local_request(self):
            host = f"127.0.0.1:{self.server.server_port}"
            origin = self.headers.get("Origin")
            if self.headers.get("Host") == host and origin in (None, f"http://{host}"):
                return True
            self._json({"error": "invalid_host_or_origin"}, 403)
            return False

        def _state(self, image):
            ok, png = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            if not ok:
                self._json({"error": "png_encoding_failed"}, 500)
                return
            first_stamp = controller.capture_times[0] if controller.frame_count else None
            self._json(dict(status=controller.viewer.status, index=controller.index,
                            count=controller.frame_count, next_delay_s=controller.next_delay_s,
                            first_capture_s=float(first_stamp) if finite(first_stamp) else None,
                            data_label=controller.viewer.data_label, mock_provider=mock,
                            png=base64.b64encode(png).decode("ascii")))

        def do_GET(self):
            if not self._local_request():
                return
            if self.path in assets:
                self._send(*assets[self.path])
            elif self.path == "/api/state":
                self._state(controller.viewer.render())
            else:
                self._json({"error": "not_found"}, 404)

        def do_POST(self):
            if not self._local_request():
                return
            if self.path != "/api/seek":
                self._json({"error": "not_found"}, 404)
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if self.headers.get_content_type() != "application/json" or not 0 < size <= 128:
                    raise ValueError
                request = json.loads(self.rfile.read(size))
                index = request.get("index") if isinstance(request, dict) else None
                if type(index) is not int or not -1 <= index < controller.frame_count:
                    raise ValueError
            except (ValueError, UnicodeError):
                self._json({"error": "invalid_index_request"}, 400)
                return
            try:
                image = controller.seek(index)
            except (OSError, ValueError, RuntimeError) as exc:
                self._json({"error": str(exc)}, 500)
            else:
                self._state(image)

        def log_message(self, *_args):
            pass

    return HTTPServer(("127.0.0.1", port), Handler)


def serve(controller, port, *, mock):
    with make_server(controller, port, mock=mock) as server:
        print(f"http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
