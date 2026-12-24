"""Synchronous isolated broker, synthetic camera and two independent SQLite owners."""
from contextlib import ExitStack
from dataclasses import asdict
from queue import SimpleQueue
from threading import Event

import cv2

from agv_system.console.demo import DrivePort, drain, synthetic_frame
from agv_system.console.session import Console, Roles
from agv_system.control import ChecksPassed
from agv_system.edge import DriveService, Frame, FrameFeed, MotorDouble, Steering
from agv_system.storage import AGVStore, RPiStore, Limits, LocalFirebase, CapacityError
from agv_system.transport import AgvAdapter, SERVER, new_id
from agv_system.video.stream import FrameStamp, VideoFrame


def check(value, message):
    if not value:
        raise AssertionError(message)


def denied(call):
    try:
        call()
    except PermissionError as exc:
        return str(exc)
    raise AssertionError("거부할 화면 요청을 접수함")


class Rig(ExitStack):
    def __init__(self, root, trace):
        super().__init__()
        self.root, self.trace = root, trace
        self.t = 0
        self.wall = 1700000000
        self.cloud = LocalFirebase()
        self.outputs, self.records, self.down, self.up = [], [], [], []
        self.discards, self.errors = [], []
        self.freeze = self.full = False
        self.seq = self.n = 0
        self.screen_no = 0
        self.last_echo = -1000
        self.gate = Event()
        self.gate.set()
        self.path_ok = True

    def start(self):
        self.server(True)
        self.vehicle(True)
        self.connect()

    def store(self, cls, create):
        return self.enter_context(cls(self.root / cls.__name__, create=create,
                                      limits=Limits(2 << 20), clock=lambda: self.wall))

    def screen(self):
        self.screen_no += 1
        self.key = self.gui.open_screen()
        self.gui.action(self.key, dict(op="FOCUS", focus=1, active=True))

    def server(self, create=False):
        self.pi = self.store(RPiStore, create)
        self.gui = Console(roles=Roles(unlock=True), max_pwm=.35, clock=lambda: 70000+self.t)
        self.screen()

    def vehicle(self, create=False):
        self.a = self.store(AGVStore, create)
        self.boot = new_id()
        report = self.a.boot_report(self.boot, checks_ok=True, zero_confirmed=False)
        self.motor, self.feed, self.cycles = MotorDouble(), FrameFeed(), SimpleQueue()
        self.replies = []
        self.drive = self.enter_context(DriveService(
            self.boot, frames=self.feed, motor=self.motor, clock=lambda: self.t,
            records=self.cycles, mock_max_pwm=.35, policy_factory=lambda: self.policy))
        self.callback(self.gate.set)
        self.video = self.drive.subscribe()
        self.drive.start(locked=report.locked, checks_ok=report.checks_ok,
                         interrupted_run_id=report.interrupted_run_id)
        self.edge = AgvAdapter(DrivePort(self.drive), now_ms=self.t)

    def policy(self, frame, speed, clock):
        check(self.gate.wait(5), "추론 대기 초과")
        return Steering(self.path_ok, (speed*.8, speed), "synthetic")

    @property
    def s(self):
        return self.edge.status

    def snapshot(self):
        return self.gui.snapshot(self.key)

    def action(self, op, **kw):
        self.trace.append(dict(gui_request=op, screen=self.screen_no,
                               injected_agv_ms=self.t, boot=self.boot))
        return self.gui.action(self.key, dict(op=op, focus=1, seen=self.snapshot()["seen"], **kw))

    def mark(self, name):
        self.trace.append(dict(cause=name, injected_agv_ms=self.t, boot=self.boot))

    def connect(self):
        self.edge.prepare()
        self.gui.link(True)
        self.edge.connected(self.t)
        self.collect()
        self.tick(echo=False)

    def disconnect(self, *, broker=False):
        if broker:
            self.gui.link(False)
        else:
            self.gui.receive(self.edge.offline())
        self.pi.disconnected()
        self.edge.disconnected(self.t)
        self.collect()

    def history(self):
        for _ in range(32):
            batch = self.a.next_batch()
            if not batch:
                return
            tx, rx = self.edge.history, self.gui.control.history
            tx.send_batch(batch)
            check(self.gui.receive(*tx.outgoing()), "log/batch")
            saved = self.pi.receive(rx.take())
            rx.confirmed(batch["batch_id"], batch["run_id"], saved["stored_ids"])
            check(self.edge.receive(*rx.outgoing()), "log/receipt")
            check(self.a.apply_receipt(tx.take()) == len(batch["items"]), saved)
        raise AssertionError("backlog")

    def collect(self, *, sync=True):
        for c in drain(self.cycles):
            r, s = c.result, c.result.status
            self.trace.append(dict(agv_ms=c.ms, boot=s.boot_id, state=s.state,
                                   epoch=s.drive_epoch, run=s.run_id, mission=s.mission_id,
                                   connection=s.connection_id, session=s.session_id,
                                   authority=s.authority, loss_policy=s.loss_policy,
                                   tick=r.tick.tick_id if r.tick else None,
                                   permit=asdict(r.permit) if r.permit else None,
                                   inhibits=s.inhibits, output=s.motor_output, physical=s.physical_stop,
                                   stop=asdict(r.stop) if r.stop else None,
                                   detected_ms=r.stop.requested_ms if r.stop else None,
                                   zero_write_ms=[o.ms for o in c.outputs if not any(o.pwm)],
                                   physical_stop_ms=None,
                                   writes=[asdict(o) for o in c.outputs],
                                   api_return_ms=[o.ms for o in c.outputs if o.stop_id and self.motor.auto_reply],
                                   events=[(e.type,e.reason) for e in r.records],
                                   drops=r.drops, acks=[asdict(a) for a in r.acks],
                                   discarded=c.discarded_frame))
            self.outputs.extend(c.outputs)
            for o in c.outputs:
                if any(o.pwm):
                    p = o.permit
                    check(s.state in {"AUTO_ACTIVE", "MANUAL_ACTIVE"} and s.authority == "REMOTE"
                          and s.link_ok and p and p.issued_ms <= o.ms, f"무권한 출력 {o}")
                    check(p and p == r.permit and not r.stop and not s.inhibits
                          and (p.boot_id,p.run_id,p.mission_id,o.epoch,p.state) ==
                          (s.boot_id,s.run_id,s.mission_id,s.drive_epoch,s.state)
                          and o.ms < o.until_ms <= p.expires_ms, f"오래된 출력 {o}")
            if c.discarded_frame:
                self.discards.append(c.discarded_frame)
            if r.lock_write:
                self.replies.append(self.a.store_lock(r.lock_write))
            for e in r.records:
                self.records.append(e)
                try:
                    self.a.record(e)
                except CapacityError as exc:
                    if not self.full:
                        raise
                    self.errors.append(str(exc))
        if not self.edge.connection_id or not self.gui.link_online:
            return
        for packet in self.edge.outgoing():
            self.up.append(packet)
            self.gui.receive(packet)
        if sync:
            self.history()
            ctx = self.gui.storage_context()
            if ctx:
                self.pi.reconcile(*ctx[2:5])
                run = self.pi.active_run
                prog = self.pi.progress(run) if run else None
                opened = bool(prog and prog["high"] and not prog["missing_ranges"]
                              and prog["final_seq"] is None)
                self.gui.storage_status(ctx, self.pi.stats(), opened=opened)

    def tick(self, *events, dt=50, echo=True, sync=True, wait=True):
        online = bool(self.edge.connection_id and self.gui.link_online)
        if online:
            # The server and broker continue even when there is no responding GUI.
            if self.key is not None and echo and self.t-self.last_echo >= 100:
                view = self.snapshot()
                if view["owner"] and not view["stop_pending"]:
                    self.action("ECHO")
                    self.last_echo = self.t
            for packet in self.gui.outgoing():
                self.down.append(packet)
                accepted = self.edge.receive(packet)
                if packet.name in {"cmd/stop", "link/echo"}:
                    self.trace.append(dict(downlink=packet.name, payload=packet.read(SERVER),
                                           received=accepted, queued_agv_ms=self.t))
        self.t += dt
        self.n += 1
        self.feed.offer(Frame(self.boot, self.n, self.t, synthetic_frame(self.n)))
        replies, self.replies = self.replies, []
        self.edge.step(self.t, *events, *replies, telemetry=dict(storage=self.a.stats()))
        if wait:
            self.drive.wait_inference()
            self.edge.step(self.t)
        self.collect(sync=sync)
        frame = self.video.poll()
        if online and frame and not self.freeze:
            ok, jpeg = cv2.imencode(".jpg", frame.bgr)
            check(ok, "JPEG")
            self.gui.offer_video(VideoFrame(FrameStamp(self.boot,self.n,self.t), jpeg.tobytes()))
            if self.key is None:
                return self.s
            token, video = self.gui.video(self.key)
            video.decode_rgb()
            self.action("DISPLAY", frame=token)
            self.token = token
        return self.s

    def stopped(self, since):
        bad = [o for o in self.outputs[since:] if any(o.pwm)]
        check(not bad and not any(self.motor.pwm) and self.drive.result.permit is None,
              f"비영 출력 {bad}, 현재 {self.motor.pwm}")

    def claim(self):
        self.action("CLAIM")
        self.tick()
        self.tick()
        check(self.s.link_ok, "첫 echo")

    def open(self, env="E"):
        for _ in range(6):
            if self.snapshot()["storage"]["can_open"]:
                break
            self.tick()
        self.action("OPEN_RUN", environment=env, map="v1")
        self.tick()
        check(self.snapshot()["storage"]["opened"] and self.s.environment_id == env, "OPEN_RUN")
        return self.s.run_id

    def mode(self, mode):
        self.action("SET_MODE", mode=mode)
        self.tick()
        check(self.s.state == mode+"_READY", self.s)
        if mode == "MANUAL":
            self.tick()  # Neutral requires a tick issued after READY.

    def start_auto(self):
        self.action("START_AUTO")
        self.tick()
        check(self.s.state == "AUTO_ACQUIRE", self.s)

    def auto(self):
        self.mode("AUTO")
        self.start_auto()
        for _ in range(3):
            self.tick()
        check(self.s.state == "AUTO_ACTIVE" and any(self.motor.pwm), self.s)

    def manual(self, down=True):
        self.seq += 1
        self.action("MANUAL", frame=self.token, down=down, direction="forward", seq=self.seq)

    def press(self):
        self.manual(False)
        self.tick()
        check(self.snapshot()["armed"], "중립")
        self.manual()
        self.tick()
        check(self.s.state == "MANUAL_ACTIVE" and any(self.motor.pwm), self.s)

    def recover(self):
        self.claim()
        self.tick(ChecksPassed())
        self.action("RESET", unlock=True)
        self.tick()
        self.tick()
        check(self.s.state == "STANDBY" and not self.s.mission_id, self.s)
