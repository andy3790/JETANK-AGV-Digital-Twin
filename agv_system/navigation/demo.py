"""Small synthetic observation log. No map, network, device or model files."""

import json

from . import BlockEvent, Fix, Passage, RoadGraph, Run, TURNS, Visit


SURVEY = Run("demo", "v1", "survey", "boot")
JOB = Run("demo", "v1", "job", "boot")


def position(run=JOB, node="A", direction="forward", approach="main"):
    return Fix(run=run, node_id=node, direction=direction, approach=approach,
               frame_id=900, capture_ms=45000, confirmed=True)


def example():
    graph = RoadGraph("demo", "v1", "synthetic")
    graph.begin(SURVEY)
    first = {}

    def visit(i, node, segment=None, *, turn=None, direction="forward", confirmed=True):
        tag = f"v{i}"
        is_stop = node in ("A", "B")
        v = Visit(visit_id=tag, node_id=node, match_ref=f"association-{i}",
                  revisit_of=first.get(node), frame_id=i*50, capture_ms=i*2500,
                  kind="stop" if is_stop else "junction" if node == "J" else "marker",
                  color="blue" if is_stop else None, confidence=.9,
                  area_id=f"area-{node}" if is_stop else None,
                  stop_id=f"stop-{node}" if is_stop else None)
        first.setdefault(node, tag)
        via = None
        if segment:
            via = Passage(segment_id=segment, from_visit=f"v{i-1}", direction=direction,
                          entry="main", exit="main", confidence=.85,
                          traversal_ref=(f"survey/{segment}@{(i-1)*50}-{i*50}"
                                         if confirmed else None),
                          turn=turn, branch_ref=f"exit-{i}" if turn else None,
                          arrival_ref=f"arrival-{i}" if is_stop and confirmed else None)
        graph.observe(SURVEY, v, via)

    visit(1, "A")
    visit(2, "J", "AJ")
    visit(3, "B", "JB", turn="LEFT")
    visit(4, "J", "BJ")
    visit(5, "K", "JK", turn="RIGHT")
    visit(6, "B", "KB")
    visit(7, "J")  # gap
    visit(8, "A", "JA", direction="reverse", turn="RIGHT")
    visit(9, "B", "AB", confirmed=False)
    graph.end(SURVEY)
    graph.begin(JOB)
    return graph


def main():
    graph = example()
    fix = position()
    direct = graph.preview(JOB, fix, "stop-B", agv_now_ms=45010, supported_turns=TURNS)
    graph.block(BlockEvent(JOB, "JB", 1, True))
    detour = graph.preview(JOB, fix, "stop-B", agv_now_ms=45020, supported_turns=TURNS)
    print(json.dumps(dict(before=direct, after=detour, graph=graph.snapshot()), indent=2))


if __name__ == "__main__":
    main()
