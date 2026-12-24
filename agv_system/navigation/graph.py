"""Local, serial observation ledger and directed unit-cost route previews."""

from collections import defaultdict, deque
from copy import deepcopy
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import tempfile


TURNS = frozenset(("LEFT", "STRAIGHT", "RIGHT"))
DIRECTIONS = ("forward", "reverse")
MIN_CONFIDENCE = .65


class Rejected(ValueError):
    """The message is a stable, machine-readable reason."""


def require(ok, reason):
    if not ok:
        raise Rejected(reason)


def ids(*values):
    require(all(type(v) is str and v and v == v.strip() for v in values), "INVALID_ID")


def uint(*values):
    require(all(type(v) is int and v >= 0 for v in values), "INVALID_COUNTER")


def score(value):
    require(type(value) in (int, float) and 0 <= value <= 1, "INVALID_CONFIDENCE")


@dataclass(frozen=True)
class Run:
    environment_id: str
    map_version: str
    run_id: str
    boot_id: str

    def __post_init__(self):
        ids(self.environment_id, self.map_version, self.run_id, self.boot_id)


@dataclass(frozen=True, kw_only=True)
class Visit:
    """One landmark encounter. No association => an isolated candidate ID."""

    visit_id: str
    frame_id: int
    capture_ms: int
    kind: str
    confidence: float
    color: str | None = None
    node_id: str | None = None
    match_ref: str | None = None
    revisit_of: str | None = None
    area_id: str | None = None
    stop_id: str | None = None

    @property
    def key(self):
        return self.node_id or "?" + self.visit_id


@dataclass(frozen=True, kw_only=True)
class Passage:
    """Observed traversal from the immediately preceding visit of this run."""

    segment_id: str
    from_visit: str
    confidence: float
    direction: str | None = None
    entry: str | None = None
    exit: str | None = None
    traversal_ref: str | None = None
    turn: str | None = None
    branch_ref: str | None = None
    arrival_ref: str | None = None


@dataclass(frozen=True, kw_only=True)
class Fix:
    run: Run
    node_id: str
    direction: str
    approach: str
    frame_id: int
    capture_ms: int
    confirmed: bool


@dataclass(frozen=True)
class BlockEvent:
    run: Run
    segment_id: str
    sequence: int
    blocked: bool


class RoadGraph:
    """One map and evidence source per instance. Mutate on one owner thread."""

    def __init__(self, environment_id, map_version, source):
        ids(environment_id, map_version)
        require(source in ("synthetic", "double", "replay", "observed"), "INVALID_SOURCE")
        self._scope = dict(environment_id=environment_id, map_version=map_version,
                           source=source)
        self._active = self._last = self._watermark = None
        self._latest_fix = None
        self._suspended = False
        self._runs = set()
        self._visits = {}
        self._proofs = set()
        self._nodes = {}
        self._stops = {}
        self._edges = {}
        self._blocks = {}
        self._journal = []

    def _check(self, run):
        require(not self._suspended, "RECONCILE_RUN")
        require(isinstance(run, Run) and run == self._active, "RUN_MISMATCH")

    def begin(self, run: Run):
        require(isinstance(run, Run) and run.environment_id == self._scope["environment_id"]
                and run.map_version == self._scope["map_version"], "MAP_MISMATCH")
        require(self._active is None and run.run_id not in self._runs, "RUN_CONFLICT")
        self._active = run
        self._runs.add(run.run_id)
        self._journal.append(dict(op="begin", run=asdict(run)))

    def end(self, run: Run):
        self._check(run)
        self._active = self._last = self._watermark = None
        self._latest_fix = None
        self._journal.append(dict(op="end"))

    def previous(self, run):
        self._check(run)
        return self._last

    def _validate_visit(self, v):
        ids(v.visit_id)
        uint(v.frame_id, v.capture_ms)
        score(v.confidence)
        require(v.kind in ("marker", "junction", "stop"), "INVALID_KIND")
        require(v.visit_id not in self._visits, "DUPLICATE_VISIT")
        if self._watermark:
            require(v.frame_id > self._watermark.frame_id and v.capture_ms > self._watermark.capture_ms,
                    "OUT_OF_ORDER")
        if v.color is not None:
            ids(v.color)
        if v.node_id is None:
            require(all(x is None for x in (v.match_ref, v.revisit_of, v.area_id, v.stop_id)),
                    "UNMATCHED_NODE")
            return
        ids(v.node_id, v.match_ref)
        require(not v.node_id.startswith("?") and v.confidence >= MIN_CONFIDENCE,
                "WEAK_ASSOCIATION")
        if v.kind == "stop":
            ids(v.area_id, v.stop_id)
            require(self._stops.get(v.stop_id, v.key) == v.key, "STOP_CONFLICT")
        else:
            require(v.stop_id is None and v.area_id is None, "NOT_STOP")
        existing = self._nodes.get(v.key)
        if existing:
            require(v.revisit_of == existing["first_visit"], "UNPROVEN_REVISIT")
            require(all(existing[k] == getattr(v, k)
                        for k in ("kind", "area_id", "stop_id", "color")), "NODE_CONFLICT")
        else:
            require(v.revisit_of is None, "UNKNOWN_REVISIT")

    def _passage(self, v, p):
        a = self._last
        require(a is not None and p.from_visit == a.visit_id, "NON_ADJACENT")
        ids(p.segment_id)
        score(p.confidence)
        for value in (p.entry, p.exit, p.traversal_ref, p.branch_ref, p.arrival_ref):
            if value is not None:
                ids(value)
        require(p.direction is None or p.direction in DIRECTIONS, "INVALID_DIRECTION")
        require(p.turn is None or type(p.turn) is str and p.turn in TURNS, "UNSUPPORTED_TURN")
        require(a.kind == "junction" or p.turn is None, "NOT_JUNCTION")
        require(p.branch_ref is None or p.turn is not None, "MISSING_TURN")
        require(p.arrival_ref is None or v.kind == "stop", "NOT_STOP")
        confidence = min(a.confidence, v.confidence, p.confidence)
        # A missing stop confirmation cannot erase an observed competing exit.
        exit_confirmed = bool(self._scope["source"] != "replay" and a.node_id and v.node_id
                              and p.direction and p.entry and p.exit and p.traversal_ref
                              and confidence >= MIN_CONFIDENCE
                              and (a.kind != "junction" or p.branch_ref))
        verified = exit_confirmed and (v.kind != "stop" or p.arrival_ref is not None)
        fields = dict(segment_id=p.segment_id, start=a.key, end=v.key, direction=p.direction,
                      entry=p.entry, exit=p.exit, turn=p.turn)
        existing = self._edges.get(p.segment_id)
        if existing:
            require(all(existing[k] == x for k, x in fields.items()), "SEGMENT_CONFLICT")
        return fields, dict(run_id=self._active.run_id, boot_id=self._active.boot_id,
                            to_visit=v.visit_id, exit_confirmed=exit_confirmed,
                            verified=verified, confidence=confidence,
                            from_visit=a.visit_id, traversal_ref=p.traversal_ref,
                            branch_ref=p.branch_ref, arrival_ref=p.arrival_ref)

    def observe(self, run: Run, visit: Visit, via: Passage | None = None):
        """No via means no connection, including after a gap or a new run."""
        self._check(run)
        self._validate_visit(visit)
        proofs = set()
        if visit.match_ref:
            proofs.add((run.run_id, "match", visit.match_ref))
        if via is not None:
            fields, evidence = self._passage(visit, via)
            if via.traversal_ref:
                # One source span identifies one passage, even across runs.
                proofs.add(("traversal_ref", via.traversal_ref))
            for name in ("branch_ref", "arrival_ref"):
                if evidence[name]:
                    proofs.add((run.boot_id, name, evidence[name]))
        require(self._proofs.isdisjoint(proofs), "REUSED_EVIDENCE")
        v = visit
        node = self._nodes.setdefault(v.key, dict(
            node_id=v.key, kind=v.kind, area_id=v.area_id, stop_id=v.stop_id, color=v.color,
            first_visit=v.visit_id, matched=v.node_id is not None, xy_W=None,
            confidence=v.confidence, visits=[]))
        node["visits"].append(v.visit_id)
        node["confidence"] = max(v.confidence, node["confidence"])
        if v.stop_id:
            self._stops[v.stop_id] = v.key
        self._visits[v.visit_id] = dict(**asdict(v), run_id=run.run_id, boot_id=run.boot_id)
        self._last = self._watermark = v
        self._proofs.update(proofs)
        if via is not None:
            edge = self._edges.setdefault(via.segment_id, dict(
                **fields, evidence=[], exit_confirmed=False, verified=False,
                confidence=0., distance_W=None))
            edge["evidence"].append(evidence)
            edge["exit_confirmed"] |= evidence["exit_confirmed"]
            # A strong candidate must not inflate a weaker verified traversal.
            if evidence["verified"] and not edge["verified"]:
                edge.update(verified=True, confidence=evidence["confidence"])
            elif evidence["verified"] == edge["verified"]:
                edge["confidence"] = max(edge["confidence"], evidence["confidence"])
        self._journal.append(dict(op="observe", visit=asdict(v), via=asdict(via) if via else None))
        return v.key

    def block(self, event: BlockEvent):
        self._check(event.run)
        ids(event.segment_id)
        uint(event.sequence)
        require(type(event.blocked) is bool, "INVALID_BLOCK")
        require(event.segment_id in self._edges, "UNKNOWN_SEGMENT")
        old = self._blocks.get(event.segment_id)
        if old == event:
            return
        require(not old or event.sequence > old.sequence, "STALE_BLOCK")
        self._blocks[event.segment_id] = event
        self._journal.append(dict(op="block", event=asdict(event)))

    def annotate(self, *, environment_id, map_version, registration_ref,
                 xy_W=None, distance_W=None):
        """Optional registered geometry. No creation, joining or verification."""
        require((environment_id, map_version) ==
                (self._scope["environment_id"], self._scope["map_version"]), "MAP_MISMATCH")
        ids(registration_ref)
        points, lengths = {}, {}
        require(all(x is None or type(x) is dict for x in (xy_W, distance_W)), "INVALID_LAYER")

        def finite(x):
            return type(x) in (float, int) and abs(x) <= 1e308 and math.isfinite(x)

        for key, point in (xy_W or {}).items():
            require(key in self._nodes and (point is None or type(point) in (list, tuple)
                    and len(point) == 2 and all(map(finite, point))), "INVALID_POINT")
            points[key] = None if point is None else list(point)
        for key, length in (distance_W or {}).items():
            require(key in self._edges and (length is None or finite(length) and length > 0),
                    "INVALID_DISTANCE")
            lengths[key] = length
        for key, point in points.items():
            self._nodes[key].update(xy_W=point, registration_ref=registration_ref)
        for key, length in lengths.items():
            self._edges[key].update(distance_W=length, registration_ref=registration_ref)
        self._journal.append(dict(op="annotate", environment_id=environment_id,
                                  map_version=map_version, registration_ref=registration_ref,
                                  xy_W=points, distance_W=lengths))

    def _segments(self):
        # A single command must identify one observed exit, even if another
        # exit is blocked. A block cannot disambiguate the physical fork.
        choices = defaultdict(int)
        for e in self._edges.values():
            if e["exit_confirmed"]:
                choices[e["start"], e["direction"], e["entry"], e["turn"]] += 1
        for e in self._edges.values():
            event = self._blocks.get(e["segment_id"])
            ambiguous = choices[e["start"], e["direction"], e["entry"], e["turn"]] > 1
            blocked = bool(event and event.blocked)
            yield dict(e, ambiguous=ambiguous, blocked=blocked,
                       block_event=asdict(event) if event else None,
                       available=e["verified"] and not blocked and not ambiguous)

    def snapshot(self):
        """Detached JSON view for 7B. Do not accept this as an input map."""
        return deepcopy(dict(schema="navigation/view/1", **self._scope,
                             revision=len(self._journal), nodes=list(self._nodes.values()),
                             visits=list(self._visits.values()), segments=list(self._segments())))

    def _accept_fix(self, run, fix, agv_now_ms):
        """Advance location independently of route availability and map revision."""
        self._check(run)
        require(isinstance(fix, Fix) and fix.run == run, "FIX_MISMATCH")
        ids(fix.node_id, fix.approach)
        uint(fix.frame_id, fix.capture_ms, agv_now_ms)
        require(0 <= agv_now_ms - fix.capture_ms < 200, "STALE_FIX")
        latest = self._watermark
        if latest:
            same = (fix.frame_id, fix.capture_ms) == (latest.frame_id, latest.capture_ms)
            require((same and latest.node_id == fix.node_id)
                    or (fix.frame_id > latest.frame_id and fix.capture_ms > latest.capture_ms),
                    "STALE_FIX")
        require(fix.confirmed is True and fix.direction in DIRECTIONS
                and fix.node_id in self._nodes and self._nodes[fix.node_id]["matched"],
                "UNCERTAIN_POSITION")
        previous = self._latest_fix
        if previous:
            if fix.frame_id == previous.frame_id:
                require(fix == previous, "FIX_CONFLICT")
            else:
                require(fix.frame_id > previous.frame_id and fix.capture_ms > previous.capture_ms,
                        "STALE_FIX")
        self._latest_fix = fix

    def preview(self, run: Run, fix: Fix, stop_id: str, *, agv_now_ms: int,
                supported_turns=()):
        """BFS on (node, direction, approach). No command authority."""
        self._accept_fix(run, fix, agv_now_ms)
        ids(stop_id)
        require(isinstance(supported_turns, (set, frozenset, tuple, list))
                and all(type(t) is str and t in TURNS for t in supported_turns),
                "UNSUPPORTED_TURN")
        require(stop_id in self._stops, "UNKNOWN_STOP")
        target = self._stops[stop_id]
        require(fix.node_id != target, "ALREADY_AT_STOP")
        outgoing = defaultdict(list)
        for edge in self._segments():
            if edge["available"] and (not edge["turn"] or edge["turn"] in supported_turns):
                outgoing[edge["start"], edge["direction"], edge["entry"]].append(edge)

        start = (fix.node_id, fix.direction, fix.approach)
        queue = deque([start])
        parent = {start: None}
        while queue:
            state = queue.popleft()
            if state[0] == target:
                break
            for e in sorted(outgoing[state], key=lambda x: x["segment_id"]):
                next_state = (e["end"], e["direction"], e["exit"])
                if next_state not in parent:
                    parent[next_state] = (state, e)
                    queue.append(next_state)
        else:
            raise Rejected("UNREACHABLE")

        steps = []
        while state != start:
            state, e = parent[state]
            goal = self._nodes[e["end"]]
            steps.append(dict(segment_id=e["segment_id"], direction=e["direction"],
                              start=e["start"], end=e["end"], entry=e["entry"], exit=e["exit"],
                              turn=e["turn"], area_id=goal["area_id"], stop_id=goal["stop_id"],
                              distance_W=e["distance_W"], confidence=e["confidence"]))
        steps.reverse()
        return dict(schema="navigation/preview/1", **asdict(run), source=self._scope["source"],
                    revision=len(self._journal), approved=False, stop_id=stop_id,
                    area_id=self._nodes[target]["area_id"], segments=steps)

    def recheck(self, run, fix, stop_id, previous, *, agv_now_ms, supported_turns=()):
        """Compare against the RPi-held preview. Never substitute a changed route."""
        current = self.preview(run, fix, stop_id, agv_now_ms=agv_now_ms,
                               supported_turns=supported_turns)
        require(current == previous, "PREVIEW_CHANGED")
        return current

    def save(self, path):
        """Atomically replace a trusted local ledger, never persist a fix or route."""
        path = Path(path)
        data = dict(schema="navigation/log/1", **self._scope, records=self._journal)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            tmp = Path(stream.name)
        try:
            tmp.write_text(json.dumps(data, allow_nan=False), encoding="utf-8")
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        require(data.pop("schema") == "navigation/log/1", "INVALID_SCHEMA")
        records = data.pop("records")
        graph = cls(**data)
        for row in records:
            op = row.pop("op")
            if op == "begin":
                graph.begin(Run(**row["run"]))
            elif op == "gap":
                require(graph._active is not None, "RUN_MISMATCH")
                graph._last = None
                graph._journal.append(dict(op="gap"))
            elif op == "end":
                graph.end(graph._active)
            elif op == "observe":
                via = row["via"]
                graph.observe(graph._active, Visit(**row["visit"]),
                              None if via is None else Passage(**via))
            elif op == "block":
                event = row["event"]
                event["run"] = Run(**event["run"])
                graph.block(BlockEvent(**event))
            elif op == "annotate":
                graph.annotate(**row)
            else:
                raise Rejected("INVALID_RECORD")
        graph._suspended = graph._active is not None
        return graph

    def reconcile(self, run: Run):
        """Caller has rechecked AGV state for an interrupted RPi session."""
        require(self._suspended and run == self._active, "RUN_MISMATCH")
        self._suspended = False
        self._last = None  # never stitch across the interruption
        self._journal.append(dict(op="gap"))
