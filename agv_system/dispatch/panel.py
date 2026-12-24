"""4B extension for the local synthetic operator screen."""

from agv_system.console import Console
from agv_system.edge import monotonic_ms
from agv_system.transport import EDGE, SERVER

from .route import online, require, same_run
from .scene import PWM


def destination_action(stop_id, *, focus, seen, token):
    """Local operator's preview payload. Twin suggestions never get these tokens."""
    return dict(op="DESTINATION", destination=stop_id, focus=focus, seen=seen, token=token)


class Panel(Console):
    def __init__(self, *, clock=monotonic_ms):
        # The hook is reached only after 4B validates Seen, owner, run,
        # storage, map and zero. Its result is consumed inside this lock.
        super().__init__(clock=clock, max_pwm=PWM, destination=lambda req: req,
                         source="합성 관측 · 모터 대역")
        self.simulation = None
        self._selection = None
        self._twin_context = None
        self._twin_stops = set()

    def request_from_twin(self, intent) -> bool:
        """7B's explicit, suggestion-only callback. Never return operator data."""
        with self.lock:
            sim = self.simulation
            if (type(intent) is not dict or not sim or not sim.dispatch or not self.link_online
                    or self.destination is None):
                return False
            intent = intent.copy()
            stop = intent.pop("destination_id", None)
            s = sim.runner.status
            graph = sim.graph.snapshot()
            expected = dict(boot_id=s.boot_id, connection_id=s.connection_id,
                            environment_id=s.environment_id, map_version=s.map_version,
                            run_id=s.run_id, state_rev=s.state_rev, drive_epoch=s.drive_epoch,
                            state=s.state.value, mission_id=s.mission_id, revision=graph["revision"])
            if (type(stop) is not str or intent != expected or not same_run(sim.dispatch.run, s)
                    or (graph["environment_id"], graph["map_version"]) != (s.environment_id, s.map_version)
                    or any(type(intent[k]) is not int for k in ("revision", "state_rev", "drive_epoch"))
                    or s.mission_id is not None or s.inhibits or s.pending_mode
                    or self.control.last_state is None or self._pending()
                    or any(self.control.last_state.get(k) != v for k, v in expected.items()
                           if k != "revision")
                    or not self._storage_view(self.control.view(self.monitor))["opened"]):
                return False
            if self._twin_context == expected and stop in self._twin_stops:
                return False
            previous = self._selection
            try:
                result = self.request_destination(sim.dispatch.run, stop)
            except (ValueError, PermissionError):
                result = None
            if (not isinstance(result, dict) or result.get("destination") != stop
                    or result.get("approved") is not False):
                self._selection = previous
                return False
            if self._twin_context != expected:
                self._twin_context = expected
                self._twin_stops.clear()
            self._twin_stops.add(stop)
            return True

    def request_destination(self, run, stop_id):
        """RPi callback shared with 7B. A suggestion grants no operator rights."""
        with self.lock:
            sim = self.simulation
            d = sim.dispatch if sim else None
            require(d and run == d.run, "RUN_OR_MAP_CHANGED")
            s = sim.runner.status
            require(self.link_online and online(s) and self.storage_context(), "OFFLINE")
            require(d.phase in d.SELECTABLE and s.state in ("STANDBY", "AUTO_READY")
                    and s.motor_output == "ZERO_CONFIRMED" and not self.stop_checks, "BUSY")
            require(any(n["matched"] and n["kind"] == "stop" and n["stop_id"] == stop_id
                        for n in sim.graph.snapshot()["nodes"]), "UNKNOWN_STOP")
            self._selection = d.token, s.connection_id, s.session_id, stop_id
            return dict(destination=stop_id, approved=False)

    def snapshot(self, key):
        with self.lock:
            view = super().snapshot(key)
            sim = self.simulation
            if not sim:
                return view
            graph, fix = sim.graph.snapshot(), sim.fix
            d = sim.dispatch
            s = view["state"]
            suggestion = None
            if d and self._selection and view["enabled"]:
                if self._selection[:3] == (d.token, s["connection_id"], s["session_id"]):
                    suggestion = self._selection[3]
            view.update(
                dispatch=d.view() if d else None, suggestion=suggestion,
                stops=[dict(area_id=n["area_id"], stop_id=n["stop_id"])
                       for n in graph["nodes"] if n["matched"] and n["kind"] == "stop"],
                blocked=[e["segment_id"] for e in graph["segments"] if e["blocked"]],
                position=fix.node_id if (view["current"] and fix and fix.confirmed
                                         and 0 <= sim.clock() - fix.capture_ms < 200) else None,
                audit=sim.audit.view(),
                pwm=list(sim.motor.pwm) if view["current"] else None,
            )
            return view

    def outgoing(self):
        """Bind 4B's immutable start packet before any consumer can receive it."""
        with self.lock:
            packets = super().outgoing()
            sim = self.simulation
            d = sim.dispatch if sim else None
            if d and d.phase == "QUEUED" and d.issued is None:
                for packet in packets:
                    if packet.name == "cmd/control":
                        body = packet.read(SERVER)
                        if body["command_id"] == d.command_id:
                            sim.audit.issued(d.bind_start(body))
                            break
            return packets

    def receive(self, packet):
        with self.lock:
            # A conflict ACK belongs to the changed copy. 3A otherwise treats
            # any reply after ACCEPTED as the terminal result of the original.
            if packet.name == "ack":
                try:
                    ack = packet.read(EDGE)
                    cid = ack.get("command_id")
                    if (ack.get("result") == "REJECTED" and isinstance(cid, str)
                            and self.simulation and cid in self.simulation.history.recent
                            and self.control.acks.get(cid, {}).get("result") == "ACCEPTED"):
                        return False
                except ValueError:
                    return False
            return super().receive(packet)

    def action(self, key, data):
        with self.lock:
            sim = self.simulation
            d = sim.dispatch if sim else None
            op = data.get("op")
            if op in ("STOP", "LOCK_STOP"):
                result = super().action(key, data)
                if d and (op == "STOP" or d.phase not in {"RUNNING", "STOPPING"}):
                    d.cancel()
                return result
            if op in ("FOCUS", "CLAIM", "ECHO", "CLOSE", "RESET", "RELEASE"):
                return super().action(key, data)
            if op == "OPEN_RUN":
                require(data.get("environment", "demo") == "demo" and data.get("map", "v1") == "v1",
                        "MAP_MISMATCH")
                return super().action(key, dict(data, environment="demo", map="v1"))
            if op == "END_RUN":
                require(sim and sim.runner.status.state == "STANDBY", "STOP_FIRST")
                return super().action(key, data)
            if op == "SET_MODE":
                require(data.get("mode") == "AUTO", "AUTO_ONLY")
                return super().action(key, data)
            require(op in ("DESTINATION", "APPROVE", "START"), "UNSUPPORTED_ACTION")
            require(d and data.get("token") == d.token, "STALE_ACTION")
            require(self.link_online and not super().snapshot(key)["pending"], "PENDING")
            request = super().action(key, dict(data, op="DESTINATION"))["destination"]
            args = request, sim.runner.status, sim.fix, sim.clock()
            if op == "DESTINATION":
                self.request_destination(d.run, request.destination_id)
                return d.preview(*args)
            if op == "APPROVE":
                d.approve(*args)
                sim.audit.approvals.append(d.request.request_id)
                return d.view()

            def submit():
                require(self.max_pwm == d.capabilities.max_pwm, "START_MISMATCH")
                result = Console.action(self, key, dict(data, op="START_AUTO"))
                sim.inject = data.get("obstacle") is True
                return result["id"]

            return dict(id=d.queue_start(*args, submit))
