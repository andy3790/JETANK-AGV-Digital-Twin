"""RPi display mirror and one pending destination. No MQTT, controller or start API."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from threading import Lock, Thread
from time import monotonic
from uuid import uuid4

from .course import plan
from .mat import COLORS, LABELS, ROADS

OBS = json.loads(Path(__file__).with_name('observed.json').read_bytes())
if OBS['source'] != 'observed' or set(OBS['segments']) - ROADS.keys():
    raise ValueError('wrong mat')
MAP = dict(colors=COLORS,labels=LABELS,observed=dict(source=OBS['source'],stops=OBS['stops']))


def restrictions(blocked):
    return (ROADS.keys() - OBS['segments'].keys()) | set(blocked)


def options(blocked):
    goals = []
    for goal in OBS['stops']:
        try:
            plan(goal,blocked=restrictions(blocked))
        except ValueError:
            continue
        goals.append(goal)
    return goals


class Offers:
    def __init__(self, clock=monotonic):
        self.clock = clock
        self.lock = Lock()
        self.stamp = self.deadline = 0.
        self.scene = None
        self.view = {}
        self.context = self.offer = self.pending = None
        self.choices = []

    def expire(self, now):
        if now-self.stamp >= 1. or now >= self.deadline:
            self.offer = self.pending = None

    def update(self, context, view, allowed):
        with self.lock:
            now = self.clock()
            self.expire(now)
            if context != self.context or not allowed:
                self.offer = self.pending = None
            self.context, self.view, self.stamp = context, view, now
            self.choices = list(allowed)
            if allowed and not self.pending and not self.offer:
                self.offer, self.deadline = uuid4().hex, now+20
            return self.pending

    def submit(self, body):
        with self.lock:
            now = self.clock()
            self.expire(now)
            if (type(body) is not dict or set(body) != {'goal','offer'}
                    or not self.offer or body['offer'] != self.offer
                    or body['goal'] not in self.choices):
                return False
            self.pending = body['goal']
            self.offer, self.deadline = None, now+15
            return True

    def take(self, goal, context):
        with self.lock:
            self.expire(self.clock())
            if self.context != context or not goal or self.pending != goal:
                return False
            self.pending = None
            return True

    def snapshot(self):
        with self.lock:
            now = self.clock()
            self.expire(now)
            alive = now-self.stamp < 1.
            return dict(self.view, offer=self.offer, pending=self.pending, panel=alive,
                        available=self.choices if self.offer else [])


def serve(offers, address, port):
    html = Path(__file__).with_name('twin.html').read_bytes()
    mat = json.dumps(MAP).encode()

    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            super().setup()
            self.connection.settimeout(1.5)

        def log_message(self, *args):
            pass

        def answer(self, data, kind='application/json', status=200):
            self.send_response(status)
            self.send_header('Content-Type',kind+'; charset=utf-8')
            self.send_header('Cache-Control','no-store')
            self.send_header('Content-Length',str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == '/':
                self.answer(html,'text/html')
            elif self.path == '/map':
                self.answer(mat)
            elif self.path == '/scene':
                d = offers.scene() if offers.scene else None
                self.answer(json.dumps(d,allow_nan=False).encode())
            elif self.path == '/state':
                self.answer(json.dumps(offers.snapshot(),allow_nan=False).encode())
            else:
                self.send_error(404)

        def do_POST(self):
            if self.path != '/proposal':
                return self.send_error(404)
            try:
                n = int(self.headers['Content-Length'])
                if not 0 < n <= 180 or self.headers['Content-Type'] != 'application/json':
                    raise ValueError
                data = json.loads(self.rfile.read(n))
            except (TypeError, ValueError, OSError, RecursionError):
                return self.send_error(400)
            ok = offers.submit(data)
            self.answer(b'{"queued":true}' if ok else b'{"queued":false}',status=202 if ok else 409)

    http = ThreadingHTTPServer((address,port),Handler)
    Thread(target=http.serve_forever,args=(.1,),daemon=True).start()
    return http
