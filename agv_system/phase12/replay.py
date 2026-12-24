"""Check real upper-camera tracks offline. Zero and stationary samples are simulated."""
import argparse
import json
from pathlib import Path

from .course import STOPS, plan
from .session import Mission


def read(folder, tag):
    audit = json.loads((folder / (tag + "-audit.json")).read_text(encoding="utf8"))
    begin = audit["lap"]["first_motion_s"] - .20
    rows = (folder / (tag + ".jsonl")).read_text(encoding="utf8").splitlines()
    return [pt for t, pt, state, _ in map(json.loads, rows) if t >= begin and state != "post"]


def simulate(points, spec):
    if not points:
        raise ValueError("empty track")
    m = Mission("offline", 0, False)
    for i in range(1, 4):
        m.position(i*.15, i*.15, i, points[0])

    def send(op, now):
        d = m.report(now)
        m.command(dict(session=d["session"], op=op, seq=d["seq"], owner="A"*32,
                       spec=spec, token=d["token"]), now)

    send("reserve", .46)
    send("start", .48)
    for i, pt in enumerate(points, 4):
        t = i*.14
        send("echo", t)
        m.position(t, t, i, pt)
        if m.phase == "stopping":
            m.returned(t+.02, True, m.reason)
            break
    for j in range(i+1, i+7):
        m.position(j*.14, j*.14, j, pt)
    return dict(phase=m.phase, reason=m.reason, at=m.point, stage=m.trip.stage if m.trip else 0)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("logs", type=Path)
    p.add_argument("--export", type=Path)
    args = p.parse_args()
    tracks = {i: read(args.logs, "route0"+str(i)) for i in (4, 5)}
    if args.export:
        args.export.mkdir(parents=True, exist_ok=True)
        for i, pts in tracks.items():
            with (args.export / ("route0%d.xydata" % i)).open("x", encoding="utf8") as out:
                for point in pts:
                    print(json.dumps(point), file=out)
    for goal in STOPS:
        track = 4 if goal == "inner" else 5
        spec = plan("home", "STRAIGHT", "RIGHT") if goal == "home" else plan(goal)
        verdict = simulate(tracks[track], spec)
        print(goal, spec["mode"], track, verdict)
        if verdict["phase"] != "arrived":
            raise ValueError("arrival " + goal)
    for goal, track in (("inner", 5), ("purple", 4)):
        verdict = simulate(tracks[track], plan(goal))
        print(goal, track, verdict)
        if verdict["reason"] != "wrong_branch":
            raise ValueError("missed mismatch " + goal)


if __name__ == "__main__":
    main()
