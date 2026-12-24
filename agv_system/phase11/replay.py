"""Six complete R12 recordings, separate observation and mock output passes."""
import argparse
from collections import Counter
import json
from pathlib import Path

import cv2
import numpy as np

from agv_system.edge import Frame, RejoinModel
from agv_system.edge.replay import check_sources, images, replay, SESSIONS, switch
from agv_system.missions.junction import JunctionSelector
from .shadow import Observer, Scorer
from .stage import session, tensor


class PreviewModel(RejoinModel):
    def __init__(self, runtime, core):
        super().__init__(runtime)
        self.core = core

    def predict(self, bgr):
        route, turn, self.visual = self.core.run(["route_logits", "steering", "visual"],
                                                {"image": tensor(bgr)})
        if (route.shape != (1, 3, 56, 56) or not np.isfinite(route).all()
                or turn.shape != (1, 1) or not abs(turn.item()) <= 1.001):
            raise ValueError("bad preview output")
        weights = np.exp(route[0] - route[0].max(axis=0))
        return weights / weights.sum(axis=0), turn.item()


class ForkScan:
    """Look for contiguous entry, selection and exit evidence. Never send preview PWM."""
    def __init__(self):
        self.active = {}
        self.attempts = []

    def step(self, frame, now, lane, competing):
        for command in ("LEFT", "STRAIGHT", "RIGHT"):
            if command in self.active:
                selector, row = self.active[command]
            elif competing:
                selector, row = JunctionSelector(command), None
            else:
                continue
            choice = selector.step(frame, now, lane)
            if row is None:
                if choice.phase != "ENTRY":
                    continue
                row = dict(command=command, entry=frame.frame_id, selected=0)
                self.attempts.append(row)
                self.active[command] = selector, row
            if choice.phase == "SELECTED":
                row["selected"] += 1
            row.update(last=frame.frame_id, phase=choice.phase, reason=choice.reason)
            if choice.phase in ("ABORTED", "REACQUIRED"):
                del self.active[command]


def observe(folder, model, scorer):
    observer = Observer(scorer, (.08, 0.))  # fixed comparison, not a sensor value
    fork = ForkScan()
    causes, stops = Counter(), []
    policy = model.new_policy(seconds=lambda: control)
    for row, bgr in images(folder):
        captured, control = row["capture_mono_s"], row["control_mono_s"]
        now = int(control * 1000)
        frame = Frame(folder.name, row["frame"], int(captured * 1000), bgr, capture_mono_s=captured)
        lane = policy(frame, row["slider_pwm"], lambda: now)
        causes[lane.cause] += 1
        evidence = observer.observe(frame, model.visual, now)
        if evidence is None:
            fork.active.clear()
            continue
        _, _, obs, competing = evidence
        for stop in obs.stops:
            stops.append(dict(frame=frame.frame_id, color=stop.color, center=stop.center_px,
                              motion=stop.motion, confidence=stop.confidence, identified=False))
        fork.step(frame, now, lane, competing)
    if sum(causes.values()) != SESSIONS[folder.name]:
        raise ValueError("incomplete session")
    return dict(session=folder.name, causes=causes, stop_candidates=stops,
                forks=fork.attempts, **observer.report())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("drive", "observe"))
    parser.add_argument("runtime", type=Path)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    rt = args.runtime
    base = rt.parent / "sessions"
    check_sources(rt)
    core = session(args.bundle / "visual.onnx")
    if args.mode == "drive":
        model = RejoinModel(rt)
        model._session = core
        model.check_examples(rt)
    else:
        model = PreviewModel(rt, core)
        scorer = Scorer(args.bundle / "scorer.npz")
    with args.out.open("x", encoding="utf8") as out:
        if args.mode == "drive":
            print(json.dumps(switch(base / "e70c5bbb", model)), file=out)
        for key in SESSIONS:
            folder = base / key
            report = replay(folder, model) if args.mode == "drive" else observe(folder, model, scorer)
            print(json.dumps(report, allow_nan=False), file=out, flush=True)
            print(key, report.get("counts", report.get("pwm_exact")), flush=True)


if __name__ == "__main__":
    main()
