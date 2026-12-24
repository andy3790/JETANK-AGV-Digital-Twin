"""Repeat and audit virtual-clock traces. Write to a new artifact directory."""

import argparse
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path

from agv_system.control import BootReport, Connected, Disconnected, Message

from .drive import SafetyDrive
from .fixture import verified
from .trials import SEGMENT, Trial, stop


CASES = {
    "arrival": "DESTINATION_REACHED",
    "reconnect_expiry": "LOCAL_TIMEOUT",
    "obstacle": "COLLISION_UNSAFE",
    "obstacle_loss": "COLLISION_UNSAFE",
    "branch": "SEGMENT_UNCERTAIN",
    "unknown": "COLLISION_UNSAFE",
    "stale": "COLLISION_UNSAFE",
    "stop_loss": "OPERATOR",
    "lock_reconnect": "OPERATOR",
    "handover_gap": "HANDOVER_EXPIRED",
    "camera_gap": "OBSERVATION_EXPIRED",
    "reboot": "RESTART",
}


def require(ok, what):
    if not ok:
        raise AssertionError(what)


def exercise(case):
    g = Trial()
    g.active()
    require(g.r.permit and any(g.drive.motor.pwm), "remote positive control")
    old = g.r.permit
    if case == "obstacle_loss":
        g.lose(g.sample(dt=5, state="blocked"))
    elif case == "stop_loss":
        g.step(g.t+5, stop(), Disconnected("C"))
    else:
        g.lose()
        require(g.s.state == "AUTO_LOCAL" and g.s.drive_epoch > old.drive_epoch, "handover")
        require(not g.r.permit and not any(g.drive.motor.pwm), "old PWM survived loss")
        if case == "handover_gap":
            g.step(old.expires_ms, g.sample(dt=old.expires_ms-g.t))
        else:
            g.step(g.t+25, g.sample())
            require(g.r.permit and any(g.drive.motor.pwm), "local positive control")
            g.reconnect()
            require(not g.s.session_id and all(a.result == "REJECTED" for a in g.r.acks)
                    and len(g.r.acks) == 2, "reconnect claim or start")
            if case == "arrival":
                g.approach()
                require(g.drive.decision.phase == "REQUEST_STOP", "5B stop window")
                require(g.trace[-2]["pwm"] == (.1, .1), "missing slowdown")
            elif case == "reconnect_expiry":
                while g.t + 50 < 880:
                    g.step(g.t+50, g.sample(dt=50))
                    require(g.r.permit, "early loss of authority")
                g.step(880, g.sample(dt=880-g.t))
            elif case == "reboot":
                delayed = g.sample()
                g.drive = SafetyDrive("B2", mock_max_pwm=.35, profile=verified(SEGMENT))
                g.step(0, BootReport(False, True, True, "A"), Connected("C3"))
                require("TO_CHECKPOINT" not in g.s.capabilities, "restored approval")
                g.step(50, delayed, g.request)
            elif case == "lock_reconnect":
                g.step(g.t+25, g.sample(), stop("LOCK_STOP"))
                require(g.r.lock_write and g.r.lock_write.locked, "lock missing")
            elif case == "camera_gap":
                deadline = g.drive.motor.until_ms
                g.step(deadline-1)
                require(g.drive.output is None and g.drive.motor.until_ms == deadline,
                        "sample reissued")
                g.step(deadline)
            elif case == "branch":
                g.step(g.t+25, g.sample(confirmed=False))
            elif case == "stale":
                fresh = g.sample()
                g.step(g.t+25, replace(fresh, passage=replace(fresh.passage, frame_id=1)))
            else:
                g.step(g.t+25, g.sample(state="blocked" if case == "obstacle" else "unknown"))
    if case != "reboot":
        require(g.r.stop and g.drive.output and g.drive.output.stop_id == g.r.stop.stop_id
                and not any(g.drive.output.pwm), "missing same-step zero")
        g.reply()
        require(g.s.motor_output == "ZERO_CONFIRMED", "missing reply")
    g.step(g.t+1, Connected("C4"))
    for _ in range(4):
        g.step(g.t+50, g.request, g.start(mission_id="M2"))
    return g.trace


def audit(case, trace):
    counts = Counter(deadline_extensions=0, held_pwm=0, new_missions=0, restarts=0)
    expected = 50 + 900 - 70
    stopped = False
    events = []
    applied = set()
    for c in trace:
        r, now, write = c["result"], c["ms"], c["write"]
        s, p = r["status"], r["permit"]
        events.extend(r["records"])
        if s["state"] == "AUTO_LOCAL":
            require(s["authority"] == "LOCAL" and not s["session_id"]
                    and (s["run_id"], s["mission_id"], s["segment_id"]) == ("A", "M", "X-Y"),
                    "local context")
            deadline = now + s["remaining_local_ms"]
            counts["deadline_extensions"] += int(deadline > expected or
                                                 (p is not None and p["expires_ms"] > expected))
            require(deadline == expected, "deadline moved")
        if write and any(write["pwm"]):
            require(p and not r["stop"] and not s["inhibits"] and p == write["permit"]
                    and s["collision_state"] == "CLEAR" and s["drive_epoch"] == p["drive_epoch"]
                    and p["issued_ms"] == now < write["until_ms"] <= min(p["expires_ms"], now+180),
                    "bad motor write")
            key = (p["boot_id"], p["drive_epoch"], p["frame_id"])
            counts["held_pwm"] += int(key in applied or p["frame_id"] not in c["frames"])
            applied.add(key)
        if not p or "Disconnected" in c["inputs"] or r["stop"] or now >= p["expires_ms"]:
            counts["held_pwm"] += int(any(c["pwm"]))
        if ((applied and r["stop"])
                or any(e["type"] == "INTERRUPTED" for e in r["records"])):
            stopped = True
        if stopped:
            counts["restarts"] += int(bool(p or any(c["pwm"]) or s["state"] == "AUTO_LOCAL"))
        require(s["physical_stop"] == "UNKNOWN", "unsupported physical claim")
    kinds = Counter(e["type"] for e in events)
    require(stopped and kinds["RUNNING"] and kinds["ACQUIRING"], "incomplete trial")
    counts["new_missions"] = max(kinds["ACQUIRING"], kinds["RUNNING"]) - 1
    require(kinds["AUTO_LOCAL"] == int(case not in ("stop_loss", "obstacle_loss")), "entry count")
    require(kinds["SEGMENT_BLOCKED"] == int(case.startswith("obstacle")), "block count")
    require(kinds["COMPLETED"] == int(case == "arrival"), "completion count")
    require(any(e["reason"] == CASES[case] for e in events), case)
    require(not any(counts.values()), dict(counts))
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeat", type=int, default=5)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("repeat must be positive")
    args.out.mkdir()
    total = Counter()
    for case in CASES:
        with (args.out / (case + ".jsonl")).open("x", encoding="utf-8") as file:
            for _ in range(args.repeat):
                trace = exercise(case)
                file.write(json.dumps(trace) + "\n")
                total.update(audit(case, trace))
    summary = dict(source="synthetic_motor_double", physical_stop="UNKNOWN",
                   cases=CASES, repeat=args.repeat, trials=args.repeat*len(CASES), violations=total)
    (args.out / "index.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
