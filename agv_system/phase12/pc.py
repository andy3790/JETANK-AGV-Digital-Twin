"""Optional, loopback-only PC workspace, with the existing 7B viewer at /recording."""
import argparse
from http.client import HTTPConnection, HTTPException
from ipaddress import ip_address
import json
from pathlib import Path
from urllib.parse import urlsplit

from .bridge import MAP


def workspace(root, pi, port=8095, three=None, session=None, remote_port=8094):
    from virtual_track.reconstruction.twin import Twin
    from virtual_track.reconstruction.twin.server import server
    synthetic = root is not None and (Path(root) / "synthetic-scene.json").is_file()
    if synthetic and pi:
        raise ValueError("Synthetic recordings are offline only")
    if session is None:
        session = "synthetic-ccw" if synthetic else "e70c5bbb"
    http = server(Twin(), root, session, three, port)
    parent = http.RequestHandlerClass
    host = "127.0.0.1:"+str(http.server_port)
    page = Path(__file__).with_name("twin.html").read_bytes()
    # The original 7B server loads only same-origin external CSS and JS.
    style = page.split(b'<style>',1)[1].split(b'</style>',1)[0]
    script = page.split(b'<script>',1)[1].split(b'</script>',1)[0]
    page = page.replace(b'<style>'+style+b'</style>',b'<link rel="stylesheet" href="/field.css">')
    page = page.replace(b'<script>'+script+b'</script>',b'<script src="/field.js"></script>')
    address = str(ip_address(pi)) if pi else None

    class Field(parent):
        def answer(self, data, mime="application/json"):
            # Keep recorded coordinates separate from today's operating map.
            # Retain the original DOM nodes the 7B viewer uses for its status updates.
            if getattr(self,"recording_page",False) and mime == "text/html":
                html = data.decode()
                if synthetic:
                    html = html.replace("<h1>관측 지도</h1>", "<h1>합성 예제 · 관측 지도</h1>")
                marker = "<h2>방향 간선"
                if marker in html:
                    note = ('<h2>기록 재생 전용</h2><p>이전 전방 영상과 추정 이동량으로 바닥을 누적합니다. '
                            '현재 차량의 위치와 작업은 작업 구역 화면에서 확인하세요.</p>'
                            '<a href="/">작업 구역 · 목적지 제안으로 이동 →</a>')
                    if synthetic:
                        note = ("<h2>합성 예제 · 기록 재생 전용</h2>"
                                "<p>가상의 어안 영상과 모의 구동 기록을 재생합니다. "
                                "실제 장치와 연결되지 않습니다.</p>")
                    html = html.replace(marker,note+"<div hidden>"+marker,1).replace("</aside>","</div></aside>",1)
                html = html.replace('id="live"', 'id="live" hidden')
                data = html.encode()
            elif self.path == "/style.css":
                data += b"\\n[hidden]{display:none!important}aside a{color:#76ecc0;font-weight:bold}"
            return super().answer(data,mime)

        def relay(self, payload=None, path="/state"):
            if not address:
                raise OSError("offline")
            connection = HTTPConnection(address,remote_port,timeout=.7)
            try:
                if payload is None:
                    connection.request("GET",path)
                else:
                    connection.request("POST","/proposal",payload,{"Content-Type":"application/json"})
                r = connection.getresponse()
                if r.status not in (200,202):
                    raise ValueError("refused")
                return json.loads(r.read(768000))
            finally:
                connection.close()

        def do_GET(self):
            if self.headers.get("Host") != host:
                return self.send_error(403)
            if self.path == "/" and not synthetic:
                return self.answer(page,"text/html")
            if self.path == "/field.css":
                return self.answer(style,"text/css")
            if self.path == "/field.js":
                return self.answer(script,"text/javascript")
            if self.path == "/recording" or (synthetic and self.path == "/"):
                self.recording_page = True
                self.path = "/"
                return super().do_GET()
            if self.path == "/map":
                return self.answer(json.dumps(MAP).encode())
            if self.path == "/scene":
                try:
                    scene = self.relay(path="/scene")
                except (OSError,HTTPException,ValueError):
                    scene = None
                return self.answer(json.dumps(scene).encode())
            if self.path == "/state":
                try:
                    view = self.relay()
                    if not isinstance(view,dict) or not view.get("phase"):
                        raise ValueError
                except (OSError,HTTPException,ValueError,RecursionError):
                    view = dict(phase="제어기 대기",panel=False,live=True,available=[],path=[])
                return self.answer(json.dumps(dict(view,recording=True)).encode())
            return super().do_GET()

        def do_POST(self):
            if urlsplit(self.path).path != "/proposal":
                return super().do_POST()
            if (self.headers.get("Host") != host or self.headers.get("Origin") != "http://"+host
                    or self.headers.get("Content-Type") != "application/json"):
                return self.send_error(403)
            try:
                size = int(self.headers["Content-Length"])
                if not 0 < size <= 180:
                    raise ValueError
                raw = self.rfile.read(size)
                data = json.loads(raw)
                if not isinstance(data,dict) or set(data) != {"goal","offer"}:
                    raise ValueError
                if self.relay(raw) != {"queued":True}:
                    raise ValueError
            except (OSError,HTTPException,TypeError,ValueError,RecursionError):
                return self.send_error(409)
            self.send_response(202)
            self.send_header("Content-Length","0")
            self.end_headers()

    http.RequestHandlerClass = Field
    return http


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True)
    p.add_argument("--pi")
    p.add_argument("--port",type=int,default=8095)
    p.add_argument("--three")
    p.add_argument("--session", help="override the default recording key")
    p.add_argument("--remote-port",type=int,default=8094)
    with workspace(**vars(p.parse_args())) as http:
        print("http://127.0.0.1:%d/" % http.server_port,flush=True)
        http.serve_forever()
