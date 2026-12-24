"""PC-only comparison of live automatic Qt trials, AGV traces and overhead logs.

The camera, Qt and AGV clocks are independent. Never promote an in-box
emergency stop to a completed trip. No motor or network interfaces.
"""
import argparse
from ast import literal_eval
import json
from math import hypot
from pathlib import Path
from statistics import median

from agv_system.phase11.field_audit import check, read_trace
from agv_system.phase11.field_plan import topic
from agv_system.phase11.route_audit import analyze
from .course import STOPS, Trip, inside, plan
from .approach import FrontTrip, Output


def rest_metrics(goal, samples, target=None):
    """Report only the estimated centre of the chassis, in overhead pixels."""
    tail = samples[-6:]
    check(len(tail) == 6 and all(p for _, _, p in tail), "missing final positions")
    check(tail[-1][0]-tail[0][0] >= .35 and all(
        0 < b[0]-a[0] < .60 and b[1] == a[1]+1 for a, b in zip(tail, tail[1:])),
        "discontinuous final observations")
    points = [p for _, _, p in tail]
    spread = max(hypot(x-u, y-v) for x, y in points for u, v in points)
    check(spread <= 10, "not stationary")
    x, y = (median(pt[i] for pt in points) for i in (0, 1))
    left, top, right, bottom = STOPS[goal][2]
    cx, cy = target or ((left+right)/2, (top+bottom)/2)
    within = all(inside(goal, p) for p in points)
    return dict(final_xy=[x, y], spread_px=round(spread, 2), inside=within,
                target=[cx, cy], distance_px=round(hypot(x-cx, y-cy), 2) if within or target else None,
                margin_px=min(x-left, right-x, y-top, bottom-y) if within else None)


def qt_result(tag, events, final):
    """Bind the visible map click and both actions to a single live run."""
    spec = final["spec"]
    goal = spec["goal"]
    check(final["live"] is True and final["run"] == tag and spec == plan(goal), "auto run")
    check(goal != "home" or final.get("onboard"), "use lap audit for legacy full laps")
    actions = [row for row in events if row[1].startswith("PICKED_")
               or row[1] in ("RESERVE", "START")]
    check([r[1] for r in actions] == ["PICKED_"+goal, "RESERVE", "START"]
          and all(r[3] == spec for r in actions), "Qt choice or action mismatch")
    states = [r[2] for r in events if r[1] == "GUI"]
    for state in states + [r[2] for r in actions[1:]]:
        check(state["session"] == final["session"] and state["run"] == tag
              and state["live"] is True, "wrong session")
        if state["phase"] not in ("waiting", "ready"):
            check(state["spec"] == spec, "plan changed")
    phases = [s["phase"] for s in states]
    check(phases and all(states[-1][k] == final[k] for k in ("phase", "reason", "zero", "point")),
          "Qt and AGV disagree")
    check(final["zero"] is True, "unconfirmed zero")
    check([p for p in phases if p in ("reserved", "driving")] == ["reserved", "driving"],
          "missing or duplicate start")
    if final["phase"] == "arrived":
        # A short verifying state can be coalesced by the Qt display timer.
        if final.get("onboard"):
            check(phases[-1] == "arrived" and "stopping" in phases
                  and final["reason"] == "finish" and final["point"] is None, "local stop proof")
        else:
            check(phases[-3:] == ["stopping", "verifying", "arrived"]
                  and final["reason"] == "finish" and inside(goal, final["point"]), "arrival proof")
    else:
        check(final["phase"] == "stopped" and "arrived" not in phases, "unexpected termination")
    return phases


def audit(folder, tag):
    topic(tag)

    def read(path):
        return (folder/path).read_text(encoding="utf8")

    def rows(path):
        return [json.loads(s) for s in read(path).splitlines() if s.strip()]

    pc = rows(tag+".jsonl")
    gui = rows("gui/"+tag+".jsonl")
    prefix = "edge/"+tag
    log = read(prefix+".log").splitlines()
    final = json.loads(log[-1])
    onboard = final.get("onboard", False)
    pads = json.loads(read(tag+"-pads.json")) if onboard else {}
    settings = json.loads(read(prefix+".route")) if onboard else {}
    cruise = settings.get("cruise", .40)
    local = settings.get("profile") == "destination_only"
    phases = qt_result(tag, gui, final)
    spec = final["spec"]
    goal = spec["goal"]
    gaps = []
    for (a, f, _), (b, g, _) in zip(pc, pc[1:]):
        check(a < b and g == f+1, "camera sequence")
        gaps.append(b-a)
    if onboard and goal == "home" and any(row[2] is None for row in pc[-6:]):
        rest = dict(inside=None, final_xy=None, distance_px=None, margin_px=None)
    else:
        rest = rest_metrics(goal, pc, (pads or {}).get(goal))
    tracks = folder/(tag+"-tracks.jsonl")
    if onboard and tracks.exists():
        from .straight import offsets
        observations = rows(tracks.name)
        check(len(pc) == len(observations) and all(a[:2] == b[:2] for a, b in zip(pc, observations)),
              "track sequence")
        rest["green_purple"] = offsets(observations)
    # Stop scoring at the PC trigger. Holding still after arrival is not a stall.
    samples, trip = [], Trip(spec)
    for stamp, _, point in pc:
        result = trip.observe(stamp, point)
        samples.append((stamp, point, "seen" if result == "finish" else result, trip.stage))
        if result not in ("seen", "wait"):
            break
    preview, trace = read(prefix+"-view.log"), read(prefix+"-motor.log")
    route = analyze(samples, preview, trace, tag)
    # This flag belongs to a full lap, never to a branch stop.
    route.pop("verified")
    check(all(route["plan"][k] == spec[k] for k in ("green", "red")), "motor plan")
    check(route["reason"] == final["reason"] == read(prefix+".done").strip(), "stop reason")
    frames, commands, end = read_trace(preview, trace)
    profiles = [literal_eval(s[8:]) for s in trace.splitlines() if s.startswith("PROFILE ")]
    check(len(profiles) == int(onboard), "missing or unexpected motor profile")
    steer = {}
    for line in preview.splitlines():
        if line.startswith("STEER "):
            row = literal_eval(line[6:])
            check(len(row) == 12 and row[0] not in steer, "invalid steering sample")
            steer[row[0]] = row
    corrected, equal, green_errors = [], [], []
    join = settings.get("trial") in ("purple", "balance")
    entry = settings.get("trial") in ("entry", "measure")
    governor, front = Output(cruise), FrontTrip(goal, cruise, join, entry)
    old_peak, old_streak = .4, 0
    late = []
    for i, (cmd, following) in enumerate(zip(commands, commands[1:]+[end])):
        cause, pair, streak = frames[cmd[2]]
        if profiles and local:
            idx, cap, color, arm, stamp = profiles[0][i]
            check(front.observe(stamp, color, arm) == "seen", "continued after trigger")
            check(idx == cmd[2] and cap == front.limit and cap <= cruise, "profile frame or cap")
            if steer:
                check(idx in steer and steer[idx][-1] == pair, "steering preview mismatch")
                row = steer[idx]
                if color == "green" and row[3] is not None:
                    green_errors.append(row[3])
                if row[-2] != pair and not settings.get("trial"):
                    left, right = row[-2]
                    check(spec["green"] == "STRAIGHT" and row[2] is False
                          and 0 < pair[0] < left <= right == pair[1] and left-pair[0] <= .34*right+.000001,
                          "unexpected steering correction")
                    corrected.append(idx)
                if cmd[5] == cmd[6]:
                    equal.append(idx)
            pair = governor.apply(*pair, cap)
            front.applied(pair)
        elif profiles:
            # Offline compatibility with the brief straight boosts in dock01/03.
            idx, blocked, cap, _, _, _ = profiles[0][i]
            check(idx == cmd[2] and cap <= cruise, "legacy speed cap")
            clear = not blocked and max(pair) >= .36 and min(pair) >= .65*max(pair)
            old_streak = old_streak+1 if clear and cap > .4 else 0
            old_peak = min(cap if old_streak >= 4 else min(.4, cap), old_peak+.035)
            pair = tuple(round(a*(old_peak/.4), 6) for a in pair)
            pair = tuple(max(-round(.45*max(pair), 6), a) for a in pair)
        check(cmd[:2] == ("set_motors_returned", "fresh_command") and cause == "tracking"
              and streak >= 3 and pair == cmd[5:7], "camera and motor outputs disagree")
        if following[4] > cmd[7]:
            late.append([cmd[2], round((following[4]-cmd[7])*1000, 2)])
    arrived = final["phase"] == "arrived"
    if arrived and not onboard:
        check(trip.end == "finish" and rest["inside"], "arrival not supported by PC")
    if arrived and onboard:
        count, elapsed = read(prefix+".rest").split()
        check(int(count) >= 6 and .40 <= float(elapsed) <= 2.5, "unstable forward view")
        check(len(profiles[0]) == len(commands), "motor profile length")
    if steer:
        rest.update(corrected_commands=len(corrected), equal_commands=equal,
                    green_bottom_error_px=median(green_errors) if green_errors else None)
    peaks = [max(c[5:7]) for c in commands]
    duration = end[4]-commands[0][4]
    at_cruise = sum(b[4]-a[4] for a, b in zip(commands, commands[1:]+[end])
                    if max(a[5:7]) == cruise)
    return dict(tag=tag, goal=goal, qt=phases, arrived=arrived, point=final["point"],
                motor_s=round(duration, 3), cruise_s=round(at_cruise, 3),
                cruise=cruise, peak=max(peaks), at_075=peaks.count(.75), final_pwm=peaks[-1],
                max_gap=round(max(gaps), 3), nulls=sum(p is None for _, _, p in pc),
                late_returns_ms=late, route=route, **rest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("tags", nargs="+")
    args = parser.parse_args()
    for tag in args.tags:
        print(json.dumps(audit(args.folder, tag)))
