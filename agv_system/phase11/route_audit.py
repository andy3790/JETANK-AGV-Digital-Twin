"""Compare a yellow-start CCW plan, R12 selection, motor returns and overhead path."""
import argparse
from ast import literal_eval
import json
from pathlib import Path
from statistics import median

from .field_audit import check, read_trace
from .field_plan import SIDES, topic, validate
from .lap_audit import score


def corridor(positions, key):
    # Corridor bands were chosen from the visible 1280x720 printed mat and
    # the earlier matLap01 body positions. Allow an inconclusive middle zone.
    if key == "green":
        stage, low, high, left, right = 4, 250, 305, 310, 323
    elif key == "red":
        stage, low, high, left, right = 8, 390, 455, 982, 996
    else:
        raise ValueError("unknown fork")
    samples = [(x, y) for _, point, state, step in positions
               if step == stage and point and state == "seen"
               for x, y in [point] if low <= y <= high and (x < 430 if key == "green" else x > 840)]
    result = dict(samples=len(samples), median_x=None, observed=None)
    if len(samples) < 5:
        return result
    xs, ys = zip(*samples)
    mid = result["median_x"] = median(xs)
    if max(ys)-min(ys) < 30:
        return result
    if mid <= left:
        result["observed"] = "STRAIGHT"
    elif mid >= right:
        result["observed"] = "LEFT" if key == "green" else "RIGHT"
    return result


def single(text, prefix):
    rows = [line[len(prefix):] for line in text.splitlines() if line.startswith(prefix)]
    check(len(rows) == 1, "missing or duplicate " + prefix)
    return rows[0]


def analyze(positions, preview, trace, tag):
    plan = validate(literal_eval(single(preview, "PLAN ")), tag)
    check(literal_eval(single(trace, "PLAN ")) == plan, "plan mismatch")
    _, commands, end = read_trace(preview, trace)
    reason, data = single(trace, "TERMINAL ").split(" ", 1)
    terminal = literal_eval(data)
    result = dict(plan=plan, reason=reason, final_pwm=end[5:7], updates=len(commands))
    if terminal:
        kind, decided, packet = terminal
        tick, state = packet.split()
        check(kind == reason and float(tick) <= decided <= end[4]+.00001, "invalid stop clock")
        if reason == "finish":
            check(state == "finish", "no finish packet")
            result["decision_to_stop_return_ms"] = round((end[4]-decided)*1000, 2)
            result["echo_tick_to_stop_return_ms"] = round((end[4]-float(tick))*1000, 2)
    selected = {key: {} for key in SIDES}
    sent = {cmd[2] for cmd in commands if cmd[:2] == ("set_motors_returned", "fresh_command")}
    for line in preview.splitlines():
        if not line.startswith("ARM "):
            continue
        _, frame, key, command, side, rows, bottom, *_ = line.split()
        check(plan[key] == command and SIDES[key][command] == int(side), "wrong branch")
        if int(frame) in sent:
            check(int(frame) not in selected[key], "duplicate arm")
            selected[key][int(frame)] = int(bottom) >= 198 and int(rows) >= 5
    for key, frames in selected.items():
        info = result[key] = corridor(positions, key)
        info.update(active=len(frames), near=sum(frames.values()))
        info["continuous_near"] = any(all(frames.get(i+j) for j in range(3)) for i in frames)
        info["overhead_match"] = info["observed"] == plan[key]
        info["matched"] = info["continuous_near"] and info["overhead_match"]
    if any(p[2] == "finish" for p in positions):
        result["lap"] = score(positions, preview, trace)
    result["verified"] = bool("lap" in result and "decision_to_stop_return_ms" in result
                              and all(result[k]["matched"] for k in SIDES))
    return result


def load(folder, tag):
    topic(tag)

    def read(ext):
        return (folder / (tag+ext)).read_text(encoding="utf8")
    return analyze([json.loads(s) for s in read(".jsonl").splitlines()],
                   read("-view.log"), read("-motor.log"), tag)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("run")
    args = parser.parse_args()
    print(json.dumps(load(args.folder, args.run)))
