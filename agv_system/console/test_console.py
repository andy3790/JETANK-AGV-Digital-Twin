"""4B loopback integration with real storage and the 2B motor double."""
from http.client import HTTPConnection
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from threading import Event
from time import monotonic, sleep
import unittest

from . import Console, Roles
from .demo import run_demo
from .http import LocalHTTP
from .runtime import HistoryWorker, start_worker


class LocalIntegration(unittest.TestCase):
    def setUp(self):
        self.focus = 1
        artifact_root = os.environ.get("JETANK_CONSOLE_ARTIFACTS")
        if artifact_root:
            root = Path(mkdtemp(dir=artifact_root, prefix="console-test-"))
        else:
            tmp = TemporaryDirectory(prefix="console-test-")
            self.addCleanup(tmp.cleanup)
            root = Path(tmp.name)
        self.destinations = []
        self.console = Console(roles=Roles(unlock=True), max_pwm=.25,
                               destination=lambda req: self.destinations.append(req) or "QUEUED")
        self.shutdown, self.disconnect = Event(), Event()
        self.http = LocalHTTP(self.console, 0)
        history = HistoryWorker(self.console, root / "rpi", self.shutdown, create=True)
        self.workers = [start_worker(history.run), start_worker(
            run_demo, self.console, history, root / "agv", self.shutdown,
            disconnected=self.disconnect)]
        self.http_thread = start_worker(self.http.serve_forever)
        self.addCleanup(self.close_runtime)
        self.screen, self.other = self.open_screen(), self.open_screen()
        self.video = True
        self.frame = None
        self.echo = None
        self.seq = 0

    def close_runtime(self):
        self.console.close_screens()
        self.shutdown.set()
        for worker in self.workers:
            worker.join(6)
        self.http.shutdown()
        self.http.server_close()
        self.http_thread.join(3)

    def http_call(self, path, body=None, screen=None, origin=None):
        connection = HTTPConnection("127.0.0.1", self.http.server_port, timeout=2)
        headers = {"X-Jetank-Screen": screen} if screen else {}
        if body is not None:
            headers.update({"Content-Type": "application/json", "Origin": origin or self.http.url})
        try:
            connection.request("GET" if body is None else "POST", path,
                               body=None if body is None else json.dumps(body), headers=headers)
            response = connection.getresponse()
            raw = response.read()
            data = json.loads(raw) if raw and response.getheader("Content-Type").startswith(
                "application/json") else raw
            return response.status, data, response.headers
        finally:
            connection.close()

    def act(self, op, view=None, screen=None, focus=None, **fields):
        return self.http_call("/api/action", dict(op=op, seen=(view or {}).get("seen"),
                                                 focus=self.focus if focus is None else focus, **fields),
                              self.screen if screen is None else screen)[:2]

    def open_screen(self):
        status, response, _ = self.http_call("/api/screen", {})
        self.assertEqual(status, 201)
        screen = response["screen"]
        self.assertEqual(self.act("FOCUS", screen=screen, active=True)[0], 200)
        return screen

    def state(self, screen=None):
        return self.http_call("/api/state", screen=screen or self.screen)[1]

    def poll(self):
        if self.video:
            video = self.console.video(self.screen)
            if video:
                token, frame = video
                self.assertTrue(frame.jpeg.startswith(b"\xff\xd8"))
                if self.sample("DISPLAY", frame=token):
                    self.frame = token
        view = self.console.snapshot(self.screen)
        if view["owner"] and view["seen"] and self.echo != view["tick"]:
            if self.sample("ECHO", view):
                self.echo = view["tick"]
        return view

    def sample(self, op, view=None, **fields):
        try:
            self.console.action(self.screen, dict(op=op, focus=self.focus,
                                                 seen=(view or {}).get("seen"), **fields))
        except PermissionError:
            return False
        return True

    def until(self, condition, timeout=5):
        deadline = monotonic() + timeout
        while monotonic() < deadline:
            v = self.poll()
            if condition(v):
                return v
            sleep(.027)
        self.fail(f"condition timed out: {v}")

    def command(self, op, view, **fields):
        code, payload = self.act(op, view, **fields)
        self.assertEqual(code, 200, (op, payload))
        cid = payload["id"]
        return self.until(lambda v: any(r["id"] == cid and r["result"] == "APPLIED"
                                        for r in v["requests"]))

    def at(self, name, **fields):
        return self.until(lambda v: v["current"] and v["state"]["state"] == name and
                          all(v["state"][k] == x for k, x in fields.items()))

    def manual(self, down):
        self.seq += 1
        return self.act("MANUAL", self.state(), down=down, seq=self.seq, frame=self.frame,
                        direction="forward")

    def assert_manual(self, down, expected):
        status, payload = self.manual(down)
        self.assertEqual(status, expected, payload)

    def test_two_runs_contention_focus_and_disconnect(self):
        initial = self.until(lambda v: v["current"] and v["storage"]["can_open"])
        # Origin policy and a Seen borrowed from another screen.
        self.assertEqual(self.http_call("/api/screen", {}, origin="http://example.invalid")[0], 403)
        self.assertEqual(self.act("CLAIM", initial, screen=self.other)[0], 403)
        other_view = self.state(self.other)
        self.assertEqual(self.act("CLAIM", initial)[0], 200)
        self.assertEqual(self.act("CLAIM", other_view, screen=self.other)[0], 403)
        owned = self.until(lambda v: v["enabled"] and v["storage"]["can_open"])

        first = self.command("OPEN_RUN", owned, environment="mat", map="v1")["state"]["run_id"]
        opened = self.until(lambda v: v["storage"]["opened"] and v["state"]["run_id"] == first)
        self.assertEqual(opened["state"]["environment_id"], "mat")
        self.assertEqual(self.act("DESTINATION", opened, destination="A4")[0], 200)
        self.assertEqual((self.destinations[0].run_id, self.destinations[0].map_version), (first, "v1"))
        auto = self.command("SET_MODE", opened, mode="AUTO")
        self.assertEqual(auto["state"]["state"], "AUTO_READY")
        self.assertEqual(auto["state"]["mission_id"], None)
        started = self.command("START_AUTO", auto)
        self.assertEqual(started["state"]["state"], "AUTO_ACTIVE")
        manual = self.command("SET_MODE", started, mode="MANUAL")
        self.assertEqual(manual["state"]["state"], "MANUAL_READY")
        self.until(lambda v: v["video_id"] is not None and v["state"]["state"] == "MANUAL_READY")
        self.assert_manual(True, 403)
        # Fetching an image in the other tab does not give it the owner's presentation token.
        self.assertEqual(self.act("DISPLAY", screen=self.other, frame=self.frame)[0], 403)
        old = self.state()
        self.assertEqual(self.act("FOCUS", old, focus=2, active=False, seq=self.seq + 1,
                                  frame=self.frame)[0], 200)
        self.assertEqual(self.act("ECHO", old)[0], 403)
        self.assertEqual(self.act("MANUAL", old, down=True, seq=self.seq + 2, frame=self.frame,
                                  direction="forward")[0], 403)
        self.video = False
        stopped = self.until(lambda v: v["current"] and v["zero_confirmed"] and
                             any(r["op"] == "STOP" and r["result"] == "APPLIED"
                                 for r in v["requests"]))
        self.assertIsNone(stopped["video_id"])
        self.assertEqual(self.act("FOCUS", focus=3, active=True)[0], 200)
        self.focus = 3
        stopped = self.until(lambda v: v["enabled"] and v["zero_confirmed"])

        ready = self.command("SET_MODE", stopped, mode="AUTO")
        self.command("START_AUTO", ready)
        self.disconnect.set()
        offline = self.until(lambda v: not v["transport"])
        self.assertFalse(offline["zero_confirmed"])
        self.assertFalse(offline["owner"])
        self.assertEqual(self.act("STOP", offline)[0], 400)
        self.disconnect.clear()
        rejoined = self.at("LINK_LOST", run_id=first, mission_id=None)
        self.assertFalse(rejoined["owner"])
        self.assertTrue(rejoined["zero_confirmed"])
        self.assertEqual(self.act("CLAIM", rejoined)[0], 200)
        self.until(lambda v: v["owner"] and v["state"]["link_ok"])
        reset = self.command("RESET", self.state())
        self.assertEqual(reset["state"]["state"], "STANDBY")
        self.command("END_RUN", reset)
        done = self.until(lambda v: v["storage"]["can_open"] and v["state"]["run_id"] is None, timeout=12)
        self.assertGreater(done["storage"]["rpi"]["pending_count"], 0)
        second = self.command("OPEN_RUN", done, environment="mat")["state"]["run_id"]
        self.assertNotEqual(first, second)
        self.assertEqual(self.until(lambda v: v["storage"]["opened"])["state"]["map_version"], None)

        # A non-owner can stop and lock. The owner must explicitly approve unlocking.
        self.assertEqual(self.act("LOCK_STOP", screen=self.other, focus=1)[0], 200)
        locked = self.until(lambda v: v["state"]["state"] == "STOP_LOCKED" and
                            not v["lock_pending"] and v["zero_confirmed"])
        if not locked["owner"]:
            unlocked_session = self.until(lambda v: not v["state"]["session_id"])
            self.command("CLAIM", unlocked_session)
        locked = self.until(lambda v: v["owner"] and v["state"]["link_ok"])
        denied = self.act("RESET", locked)
        self.assertEqual(denied[0], 200)
        self.until(lambda v: any(r["id"] == denied[1]["id"] and r["result"] == "REJECTED"
                                 for r in v["requests"]))
        restored = self.command("RESET", self.state(), unlock=True)
        self.assertEqual(restored["state"]["state"], "STANDBY")
        self.command("END_RUN", restored)
        final = self.until(lambda v: v["storage"]["can_open"] and v["state"]["run_id"] is None, timeout=12)
        self.assertTrue(final["zero_confirmed"])
        self.assertGreater(final["storage"]["rpi"]["pending_count"], done["storage"]["rpi"]["pending_count"])
