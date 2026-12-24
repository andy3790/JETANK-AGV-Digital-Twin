"""Same-origin HTTP interface for a browser on the RPi's local desktop."""
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path

from agv_system.transport.contract import FIELD_SESSION

ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
}


class LocalHTTP(ThreadingHTTPServer):
    def __init__(self, console, port):
        self.console = console
        super().__init__(("127.0.0.1", port), Handler)
        self.authority = f"127.0.0.1:{self.server_port}"
        self.url = f"http://{self.authority}"
        self.assets = {path: ((Path(__file__).parent / filename).read_bytes(), media)
                       for path, (filename, media) in ASSETS.items()}

    def get_request(self):
        sock, address = super().get_request()
        sock.settimeout(2)
        return sock, address


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_args):
        pass

    def respond(self, status, body=b"", content_type="application/json; charset=utf-8", **headers):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; img-src 'self' blob:; frame-ancestors 'none'; "
                         "form-action 'none'; base-uri 'none'")
        for key, value in headers.items():
            self.send_header(key.replace("_", "-"), str(value))
        try:
            self.end_headers()
            if body:
                self.wfile.write(body)
        except (ConnectionError, TimeoutError):
            # The action may already be queued. Transport loss does not undo it.
            pass

    def json(self, value, status=HTTPStatus.OK):
        self.respond(status, json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8"))

    def permitted(self, *, post=False):
        if FIELD_SESSION and self.headers.get_all("X-Jetank-Field") != [FIELD_SESSION]:
            self.json({"error": "현장 Qt 제어 화면이 필요합니다"}, HTTPStatus.FORBIDDEN)
            return False
        if (self.headers.get_all("Host") != [self.server.authority]
                or (post and self.headers.get_all("Origin") != [self.server.url])):
            self.json({"error": "로컬 콘솔 주소를 확인하세요"}, HTTPStatus.FORBIDDEN)
            return False
        return True

    def body(self):
        if self.headers.get("Content-Type") != "application/json" or self.headers.get("Transfer-Encoding"):
            raise ValueError("JSON 요청이 필요합니다")
        count = int(self.headers.get("Content-Length", "0"))
        if not 0 < count <= 4096:
            raise ValueError("요청 길이를 확인하세요")
        data = json.loads(self.rfile.read(count).decode("utf-8"))
        if type(data) is not dict:
            raise ValueError("JSON 객체가 필요합니다")
        return data

    def do_GET(self):
        if not self.permitted():
            return
        console = self.server.console
        key = self.headers.get("X-Jetank-Screen")
        try:
            if self.path in self.server.assets:
                self.respond(HTTPStatus.OK, *self.server.assets[self.path])
            elif self.path == "/api/state":
                self.json(console.snapshot(key))
            elif self.path == "/api/video":
                frame = console.video(key)
                if frame:
                    token, sample = frame
                    self.respond(HTTPStatus.OK, sample.jpeg, "image/jpeg",
                                 X_Frame_Token=token, X_Frame_Id=sample.stamp.frame_id,
                                 X_Capture_Ms=sample.stamp.capture_ms)
                else:
                    self.respond(HTTPStatus.NO_CONTENT)
            else:
                self.respond(HTTPStatus.NOT_FOUND)
        except PermissionError as exc:
            self.json({"error": str(exc)}, HTTPStatus.FORBIDDEN)

    def do_POST(self):
        if not self.permitted(post=True):
            # Unread POST bytes can reset the socket before Windows sees the 403.
            # Discard only a bounded payload, after sending the refusal.
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if 0 < length <= 4096 and not self.headers.get("Transfer-Encoding"):
                    self.rfile.read(length)
            except (ValueError, OSError):
                pass
            return
        console = self.server.console
        try:
            data = self.body()
            if self.path == "/api/screen":
                self.json({"screen": console.open_screen()}, HTTPStatus.CREATED)
            elif self.path == "/api/action":
                self.json(console.action(self.headers.get("X-Jetank-Screen"), data))
            else:
                self.respond(HTTPStatus.NOT_FOUND)
        except PermissionError as exc:
            self.json({"error": str(exc)}, HTTPStatus.FORBIDDEN)
        except (ValueError, TimeoutError, RecursionError) as exc:
            self.json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
