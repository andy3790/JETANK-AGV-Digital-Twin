"""RPi control service. Serialize all public calls in one event loop."""
from collections import deque
from dataclasses import dataclass
from time import monotonic_ns

from agv_system.control import State
from .contract import EDGE, SERVER, Outbox, Packet, identifier, new_id, uint
from .history import History

STATES = frozenset(state.value for state in State)


@dataclass(frozen=True)
class Seen:
    """Opaque handle to a snapshot delivered to one authenticated screen."""
    token: str
    boot_id: str
    connection_id: str
    tick_id: int
    state_rev: int
    drive_epoch: int
    run_id: str | None
    session_id: str | None
    manual_armed: bool
    last_manual_seq: int


class ControlServer:
    def __init__(self, clock_ms=lambda: monotonic_ns() // 1_000_000):
        self.clock = clock_ms
        self._screens = {}
        self.history = History(SERVER)
        self.events = deque()
        self._event_ids = set()
        self.acks = {}
        self.last_state = self.last_state_ms = None
        self._retired = set()
        self._revision = {}
        self._tick_floor = {}
        self._snapshot_floor = {}
        self._key = None
        self._stop_id = self._lock_id = None
        self._out = Outbox()
        self.disconnected()

    def _revoke(self):
        self._owner = self._session = self._claim = None
        self._granted = False
        self._seen = {}
        self._last_echo = -1
        self._seq_epoch = None
        self._out.cancel_inputs()

    def _invalidate(self):
        self._revoke()
        self._tick = self._state = None
        self.telemetry = self.perception = None

    def disconnected(self):
        self._online = False
        self.history.reset()
        self._out = Outbox()
        self._invalidate()

    def connected(self):
        self.disconnected()
        self._online = True  # wait for new tick and state, no automatic CLAIM

    def _watch(self):
        now = self.clock()
        if self._tick and now - self._tick_ms >= 500:
            self._invalidate()
        if self._owner and now >= self._owner_until:
            # A silent foreground GUI with a live edge is distinct from losing
            # MQTT. Never override 2A's pre-approved local handover decision.
            state = self._state or {}
            local = (state.get("state") == "AUTO_LOCAL"
                     or (state.get("state") == "AUTO_ACTIVE"
                         and state.get("loss_policy") == "TO_CHECKPOINT"))
            if (self._granted and self._last_echo >= 0 and not local
                    and not self._stop_id):
                self._stop(False, "GUI_TIMEOUT")
            self._revoke()
        self._seen = {k: v for k, v in self._seen.items() if now - v[1] < 500}
        return now

    def _switch(self, key):
        if self._key:
            self._retired.add(self._key)
        self._invalidate()
        self._key = key

    def receive(self, packet: Packet):
        if not self._online:
            return False
        try:
            packet.check(EDGE)
            if packet.name == "log/batch":
                return self.history.enqueue(packet)
            data = packet.read(EDGE)
            return self._update(packet.name, data)
        except (KeyError, ValueError, TypeError):
            return False

    def _update(self, name, data):
        now = self._watch()
        boot = data["boot_id"]
        if not identifier(boot):
            return False
        if name == "event":
            eid = data["event_id"]
            if not identifier(eid) or eid in self._event_ids:
                return False
            self._event_ids.add(eid)
            self.events.append(data)
            return True
        key = boot, data["connection_id"]
        if not identifier(key[1]) or key in self._retired:
            return False
        if name == "status/availability":
            if data["online"] is False:
                self._retired.add(key)
                if key == self._key:
                    self._invalidate()
            return type(data["online"]) is bool
        if name in ("telemetry", "perception"):
            if key != self._key or not self._tick:
                return False
            setattr(self, name, data)
            return True
        rev = data["state_rev"]
        if not uint(rev) or not uint(data["drive_epoch"]):
            return False
        if name == "ack":
            if key != self._key:
                return False
            cid = data["command_id"]
            if (not identifier(cid) or not identifier(data["reason"])
                    or data["result"] not in ("REJECTED", "ACCEPTED", "APPLIED", "ABORTED")
                    or data["state"] not in STATES):
                return False
            prior = self.acks.get(cid)
            if prior and (prior["result"] != "ACCEPTED" or prior["state_rev"] > rev):
                return False
            self.acks[cid] = data
            self._revision[boot] = max(rev, self._revision.get(boot, 0))
            if cid == self._claim and data["result"] in ("REJECTED", "ABORTED"):
                self._revoke()
            if cid == self._stop_id and data["result"] == "APPLIED":
                self._stop_id = None
            if cid == self._lock_id:
                self._confirm_lock()
            return True
        if rev < self._revision.get(boot, 0):
            return False
        if name == "link/tick":
            if not uint(data["tick_id"]) or data["tick_id"] <= self._tick_floor.get(key, -1):
                return False
            if key != self._key:
                self._switch(key)
            self._tick_floor[key] = data["tick_id"]
            self._tick, self._tick_ms = data, now
        elif name == "status/state":
            sid = data["session_id"]
            if ((sid is not None and not identifier(sid))
                    or type(data["link_ok"]) is not bool or type(data["manual_armed"]) is not bool
                    or data["state"] not in STATES
                    or data["motor_output"] not in ("UNKNOWN", "ZERO_CONFIRMED")
                    or not isinstance(data.get("inhibits", []), list)
                    or not uint(data.get("last_manual_seq", 0))
                    or (data["run_id"] is not None and not identifier(data["run_id"]))
                    or not uint(data.get("snapshot_seq", 0))):
                return False
            if key in self._snapshot_floor and data.get("snapshot_seq", -1) <= self._snapshot_floor[key]:
                return False
            if "snapshot_seq" in data:
                self._snapshot_floor[key] = data["snapshot_seq"]
            if key != self._key:
                self._switch(key)
            self._state = data
            self._confirm_lock()
            self.last_state, self.last_state_ms = data.copy(), now
            if data["state"] == "FAULT" and data["motor_output"] == "UNKNOWN":
                self._revoke()
            elif self._owner:
                if sid == self._session:
                    self._granted = True
                elif self._granted or sid:
                    self._revoke()
        else:
            return False
        self._revision[boot] = rev
        return True

    def open_screen(self, *, operate=False, stop=False, unlock=False):
        """Trusted local authentication boundary. Do not bind roles from GUI input."""
        screen = new_id()
        self._screens[screen] = (operate is True, stop is True, unlock is True)
        return screen

    def _ready(self):
        return bool(self._online and self._tick and self._state
                    and self._state["state_rev"] == self._revision[self._key[0]])

    @property
    def _pending_stop(self):
        return self._lock_id or self._stop_id

    def _confirm_lock(self):
        # ACK and snapshot can arrive in either order. A lock inhibit by itself
        # can precede durable LockResult and the stop reply.
        ack = self.acks.get(self._lock_id)
        s = self._state
        if (ack and ack["result"] == "APPLIED" and s
                and (ack["boot_id"], ack["connection_id"]) == self._key
                and s["state_rev"] >= ack["state_rev"]
                and s["motor_output"] == "ZERO_CONFIRMED"
                and "STOP_LOCKED" in s.get("inhibits", ())):
            self._lock_id = None

    def view(self, screen):
        self._watch()
        if screen not in self._screens:
            raise PermissionError("unknown screen")
        current = self._ready()
        state = self._state if current else self.last_state
        seen = None
        owner = screen == self._owner and self._granted
        if current:
            seen = Seen(new_id(), *self._key, self._tick["tick_id"], state["state_rev"],
                        state["drive_epoch"], state["run_id"], state["session_id"],
                        state["manual_armed"], state.get("last_manual_seq", 0))
            self._seen[seen.token] = (screen, self._tick_ms, seen)
        stopped = bool(current and state["motor_output"] == "ZERO_CONFIRMED"
                       and not self._pending_stop)
        return dict(current=current, state=state.copy() if state else None,
                    last_state_ms=self.last_state_ms, seen=seen, owner=owner,
                    stop_pending=self._pending_stop, lock_pending=self._lock_id,
                    zero_confirmed=stopped,
                    enabled=bool(current and owner and state["link_ok"] and not self._pending_stop
                                 and "STOP_LOCKED" not in state.get("inhibits", ())))

    def _verify(self, screen, seen, limit=500, *, claim=False):
        now = self._watch()
        entry = self._seen.get(seen.token) if isinstance(seen, Seen) else None
        if (not entry or entry[0] != screen or entry[2] != seen or now - entry[1] >= limit
                or not self._ready() or self._pending_stop):
            raise PermissionError("stale or unconfirmed screen")
        if not claim and (screen != self._owner or not self._granted
                          or seen.session_id != self._session):
            raise PermissionError("not active owner")
        return entry[1]

    def claim(self, screen, seen):
        self._verify(screen, seen, claim=True)
        if (not self._screens[screen][0] or self._owner or self._state["session_id"]
                or seen.session_id or self._state["state"] in ("BOOT", "STOPPING", "AUTO_LOCAL")
                or self._state["motor_output"] != "ZERO_CONFIRMED"):
            raise PermissionError("claim unavailable")
        self._owner, self._session = screen, new_id()
        self._owner_until = self.clock() + 500
        self._claim = self._request(seen, "CLAIM", {})
        return self._claim

    def _link(self, seen):
        return dict(boot_id=seen.boot_id, connection_id=seen.connection_id,
                    tick_id=seen.tick_id, session_id=self._session)

    def echo(self, screen, seen):
        """Only invoke for a response actually returned by the foreground GUI."""
        tick_ms = self._verify(screen, seen, 250)
        if seen.tick_id <= self._last_echo:
            raise PermissionError("old echo")
        self._out.put("link/echo", self._link(seen))
        self._last_echo = seen.tick_id
        self._owner_until = tick_ms + 500

    def _request(self, seen, op, fields):
        cid = new_id()
        body = dict(self._link(seen), command_id=cid, expected_rev=seen.state_rev, op=op)
        if body.keys() & fields.keys():
            raise ValueError("reserved fields")
        self._out.put("cmd/control", body | fields)
        return cid

    def command(self, screen, seen, op, **fields):
        self._verify(screen, seen)
        if op not in ("RELEASE", "OPEN_RUN", "END_RUN", "SET_MODE", "START_AUTO", "RESET"):
            raise ValueError("unknown operation")
        if op != "RELEASE" and not self._state["link_ok"]:
            raise PermissionError("waiting for first echo")
        if fields.get("confirm_unlock") and not self._screens[screen][2]:
            raise PermissionError("unlock forbidden")
        if op in ("END_RUN", "SET_MODE", "START_AUTO"):
            if "run_id" in fields:
                raise ValueError("run_id taken from screen")
            fields["run_id"] = seen.run_id
        return self._request(seen, op, fields)

    def manual(self, screen, seen, *, deadman, throttle, steering, view_frame_id,
               input_seq=None, mock_motion=None):
        """Return wire seq, or None for a superseded GUI event."""
        self._verify(screen, seen, 150)
        s = self._state
        if (not s["link_ok"] or s["state"] not in ("MANUAL_READY", "MANUAL_ACTIVE")
                or seen.drive_epoch != s["drive_epoch"]
                or deadman and not (seen.manual_armed and s["manual_armed"])):
            raise PermissionError("manual not ready")
        if (type(deadman) is not bool
                or input_seq is not None and (not uint(input_seq) or not input_seq)):
            raise ValueError("invalid deadman or input_seq")
        if self._seq_epoch != seen.drive_epoch:
            self._seq_epoch, self._seq = seen.drive_epoch, 0
            self._input_seq = self._manual_tick = 0
            self._pressed = False
            self._release_seq = None
        # GUI event order is determined before transport seq allocation.
        # One sample per tick, except that release may replace a press.
        if (seen.tick_id < self._manual_tick
                or seen.tick_id == self._manual_tick and (deadman or not self._pressed)
                or input_seq is not None and input_seq <= self._input_seq
                or input_seq is None and self._input_seq and deadman):
            return None
        if deadman and self._release_seq is not None:
            # A press may have been in flight when the GUI released in READY.
            # Wait for a confirmed neutral or a new drive epoch.
            if s["state"] != "MANUAL_READY" or seen.last_manual_seq < self._release_seq:
                return None
        extra = {} if mock_motion is None else {"mock_motion": mock_motion}
        self._out.put("cmd/manual", dict(self._link(seen), run_id=seen.run_id,
                      drive_epoch=seen.drive_epoch, seq=self._seq + 1, deadman=deadman,
                      throttle=throttle, steering=steering, view_frame_id=view_frame_id, **extra))
        self._seq += 1
        self._manual_tick = seen.tick_id
        self._input_seq = input_seq or self._input_seq
        # Idle heartbeat neutrals must not move the acknowledgement barrier
        # indefinitely. Every actual press clears it, so the next release
        # always requires a new neutral acknowledgement from the vehicle.
        self._release_seq = None if deadman else self._release_seq or self._seq
        self._pressed = deadman
        return self._seq

    def _stop(self, lock, reason):
        if not self._online or not identifier(reason):
            raise ValueError("offline or missing reason")
        self._out.cancel_inputs()
        cid = new_id()
        if lock:
            # Only a fresh LOCK_STOP can supersede a lost lock request.
            self._lock_id, self._stop_id = cid, None
        else:
            self._stop_id = cid
        self._out.put("cmd/stop", dict(command_id=cid, reason=reason,
                                       op="LOCK_STOP" if lock else "STOP"))
        return cid

    def stop(self, screen, *, lock=False, reason="OPERATOR_STOP"):
        if screen not in self._screens or not self._screens[screen][1]:
            raise PermissionError("stop forbidden")
        return self._stop(lock, reason)

    def close_screen(self, screen):
        if screen == self._owner:
            self._revoke()
            if self._online:
                self._stop(False, "GUI_CLOSED")
        self._screens.pop(screen, None)

    def outgoing(self):
        self._watch()
        return self._out.drain()
