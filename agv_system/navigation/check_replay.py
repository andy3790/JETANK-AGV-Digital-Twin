"""Check candidate-only handling on the 5A/5B a0a1856c recording."""

import argparse
import json
from pathlib import Path

from agv_system.areas import AreaObserver
from agv_system.edge import Frame
from agv_system.edge.replay import images
from agv_system.missions.replay import replay

from . import RoadGraph, Run, Visit, candidate


def check(root):
    report = replay(root)
    session = report["session"]
    folder = root / "versions" / "12_rejoin_priority" / "sessions" / session
    run = Run("recording", "review-1", session, session)
    graph = RoadGraph(run.environment_id, run.map_version, "replay")
    graph.begin(run)
    observer = AreaObserver()
    trace = report["trace"]
    for row, bgr in images(folder):
        i = row["frame"]
        obs = observer.observe(Frame(session, i, int(row["capture_mono_s"]*1000), bgr))
        if obs.stops:
            graph.observe(run, candidate(run, obs, f"stop-{i}"))
        elif i == trace[0]["frame_id"]:
            # Preview aborted. No identity, direction or traversal can be inferred.
            graph.observe(run, Visit(visit_id=f"fork-{i}", frame_id=i, capture_ms=obs.capture_ms,
                                     kind="junction", confidence=0.))
        elif i in (1, 56, 111, 166, 221, 276, 331) and obs.areas:
            area = max(obs.areas, key=lambda a: a.confidence)
            graph.observe(run, candidate(run, obs, f"marker-{i}", component_id=area.component_id))
    graph.end(run)
    view = graph.snapshot()
    candidates = [(v["frame_id"], v["kind"], v["color"]) for v in view["visits"]]
    expected = [(1, "marker", "blue"), (56, "marker", "purple"), (111, "marker", "green"),
                (166, "marker", "orange"), (268, "junction", None), (276, "marker", "yellow"),
                (331, "marker", "red"), (370, "stop", "blue")]
    if (candidates != expected or view["segments"] or any(n["matched"] for n in view["nodes"])
            or trace[-1]["previews"]["LEFT"]["phase"] != "ABORTED"):
        raise AssertionError("unexpected recording evidence")
    return dict(session=session, frames=report["frames"], source_sha256=report["sha256"],
                candidates=candidates, confirmed_segments=len(view["segments"]),
                motor_writes=report["motor_writes"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("handoff", type=Path)
    print(json.dumps(check(parser.parse_args().handoff), indent=2))
