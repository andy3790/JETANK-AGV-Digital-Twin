"""One 3A/5B AGV owner. In-process transport and synthetic inputs only."""

from dataclasses import dataclass, replace
from queue import SimpleQueue

from agv_system.console.demo import drain
from agv_system.control import ChecksPassed, Message, Obstacle, Record
from agv_system.edge import FrameFeed, MotorDouble
from agv_system.missions import MissionRunner, RouteFix
from agv_system.navigation import Rejected, Run
from agv_system.transport import AgvAdapter, new_id

from .route import Dispatch, online, require
from .scene import PWM, Scene, lane, survey
from .starts import Audit, StartBatch, StartHistory, move_message


@dataclass(frozen=True)
class LegRecord(Record):
    segment_id: str
    area_id: str
    stop_id: str
    stop_request_id: str | None
    zero_confirmed: bool
    physical_stop: str


def stop(reason):
    return Message("cmd/stop", dict(op="STOP", command_id=new_id(), reason=reason))


class Simulation:
    """Construct, pump and close on one control thread. The panel shares its lock."""

    def __init__(self, panel, boot, *, locked=False, checks_ok=True, interrupted_run_id=None):
        self.panel, self.boot = panel, boot
        self.clock = lambda: panel.clock() + 10_000
        self.scene, self.graph, self.audit = Scene(), survey(), Audit()
        self.dispatch = self.fix = None
        self.history = StartHistory()
        self.inject = False
        self.next_frame = 0
        self.records = SimpleQueue()
        self.cycles = SimpleQueue()
        self.feed, self.motor = FrameFeed(), MotorDouble()
        self.runner = MissionRunner(boot, frames=self.feed, motor=self.motor, records=self.cycles,
                                    clock=self.clock, policy_factory=lambda: lane,
                                    locate=self.scene.locate, mock_max_pwm=PWM)
        self.runner.start(locked=locked, checks_ok=checks_ok, interrupted_run_id=interrupted_run_id)
        self.edge = AgvAdapter(self, now_ms=self.clock())
        with panel.lock:
            panel.simulation = self
            self.connect()

    def connect(self):
        self.edge.prepare()
        self.panel.link(True)
        self.edge.connected(self.clock())

    def disconnect(self):
        with self.panel.lock:
            self.panel.link(False)
            self.edge.disconnected(self.clock())
            self.fix = None

    def _begin(self, s):
        run = Run(s.environment_id, s.map_version, s.run_id, s.boot_id)
        self.graph.begin(run)
        self.scene.new_run()
        self.dispatch = Dispatch(self.graph, run, self.scene.profile)
        self.fix = None

    def _prepare(self, message, s, now):
        d = self.dispatch
        require(d is not None and self.panel.link_online, "OFFLINE")
        plan = d.prepare(message.payload, s, self.fix, now)
        self.scene.start(plan, d.route["segments"][0])
        self.obstruct = self.inject
        self.inject = False
        move = move_message(message)
        return move, dict(request=plan, fix=RouteFix(plan.leg, self.fix.frame_id,
                                                     self.fix.capture_ms, True))

    def step(self, now, *events):
        """AgvAdapter port. Never allow an unbound FOLLOW_LINE start through."""
        s, d = self.runner.status, self.dispatch
        batch = StartBatch(events, d, s, self.history, self.audit, now)
        inputs, options = batch.inputs, {}
        if batch.first:
            try:
                msg, options = self._prepare(batch.first, s, now)
                inputs.insert(batch.position, msg)
            except Rejected as exc:
                d.abort(str(exc))
                batch.reject(batch.first.payload, str(exc), batch.issued)
                batch.first = None

        moving = s.state in ("AUTO_ACTIVE", "AUTO_ACQUIRE")
        if moving:
            try:
                d.check_motion(s)
            except Rejected as exc:
                inputs.append(stop(str(exc)))
                self.interrupted = str(exc)
        if s.state in ("BLOCKED", "LINK_LOST") and s.motor_output == "ZERO_CONFIRMED":
            # Simulated entrance clear for RESET. The edge itself stays blocked.
            inputs.append(ChecksPassed())
        hazard = False
        if now >= self.next_frame:
            frame = self.scene.capture(self.boot, now, moving)
            self.feed.offer(frame)
            self.next_frame = now + 50
            if moving and s.state == "AUTO_ACTIVE" and self.obstruct and self.scene.index >= 12:
                hazard, self.obstruct = True, False
                inputs.append(Obstacle())
        if options:
            self.interrupted = None
        step = self.runner.step(*inputs, **options)
        last = step.cycles[-1].result
        after = last.status
        # A stop-window decision can yield two cycles. Keep both sets of
        # replies, records and the original tick with the final zero state.
        results = [c.result for c in step.cycles]
        acks = batch.finish(step, self.history)
        extra = []
        if hazard:
            block = self.scene.obstacle(d.plan, now, after.state_rev)
            if block and d.accept_block(block, now):
                extra.append(block)
        if d and step.rejection and options:
            self.scene.leg = None
            d.abort(step.rejection)
        if d and after.state == "STOPPING":
            d.stopping(step.reason)
        if step.event:
            event, plan = step.event, step.event.plan
            d.finish(event, after)
            if self.interrupted and event.zero_confirmed:
                d.abort(self.interrupted)
            self.scene.stopped(event, d.blocked)
            extra.append(LegRecord(event.event_id, self.boot, plan.leg.run_id, plan.leg.environment_id,
                                   plan.leg.map_version, plan.leg.mission_id, event.state_rev,
                                   plan.leg.drive_epoch, "MOVE_TO_AREA_" + event.type, event.reason,
                                   event.occurred_ms, plan.leg.segment_id, plan.area_id, plan.stop_id,
                                   event.stop_request_id, event.zero_confirmed, event.physical_stop))
        # Input rejections belong to the run at entry. A simultaneous END_RUN
        # reply may seal that run in the records from this very cycle.
        for record in batch.records:
            self.records.put(record)
        for cycle in drain(self.cycles):
            self.audit.observe(cycle)
            for record in cycle.result.records:
                self.records.put(record)
        for record in extra:
            self.records.put(record)
        self._sync(after, now)
        return replace(last, tick=next((r.tick for r in results if r.tick), None),
                       acks=acks,
                       records=tuple(batch.records) + tuple(e for r in results for e in r.records) + tuple(extra),
                       drops=tuple(x for r in results for x in r.drops))

    def _sync(self, s, now):
        if s.run_id is None:
            if self.dispatch:
                self.graph.end(self.dispatch.run)
                self.dispatch = self.fix = None
            return
        if not self.dispatch:
            self._begin(s)
        d = self.dispatch
        if not self.panel.link_online or not online(s):
            if d.phase in {"PREVIEW", "APPROVED", "QUEUED", "WAIT_FIX", "ALTERNATIVE", "LEG_COMPLETE"}:
                d.abort("OFFLINE")
            self.fix = None
            return
        if d.phase in {"PREVIEW", "APPROVED", "QUEUED"}:
            if s.state != "AUTO_READY" or s.state_rev != d.request.state_rev:
                d.abort("STALE_CONTEXT")
        if s.state in {"AUTO_READY", "STANDBY", "BLOCKED"} and s.motor_output == "ZERO_CONFIRMED":
            self.fix = self.scene.position(d.run)
            if not self.panel.stop_checks:
                d.confirm(s, self.fix, now)
        else:
            self.fix = None

    def pump(self, *events, stats=None):
        with self.panel.lock:
            for packet in self.panel.outgoing():
                if self.panel.link_online:
                    self.edge.receive(packet)
            result = self.edge.step(self.clock(), *events, telemetry=dict(storage=stats))
            for packet in self.edge.outgoing():
                if self.panel.link_online:
                    self.panel.receive(packet)
            return result

    def close(self):
        with self.panel.lock:
            try:
                self.pump(stop("DEMO_EXIT"))
                self.pump()
            finally:
                self.panel.link(False)
                self.runner.close()
