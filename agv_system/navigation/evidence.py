"""Adapters for trusted local 5A / 5B objects. No camera or vision imports."""

from dataclasses import replace

from .graph import MIN_CONFIDENCE, TURNS, Visit, ids, require, uint


def candidate(run, observation, visit_id, *, component_id=None):
    """Select a marker component, or the sole stop candidate. Never infer IDs."""
    o = observation
    require(o.boot_id == run.boot_id, "BOOT_MISMATCH")
    if component_id is not None:
        uint(component_id)
        matches = [a for a in o.areas if a.component_id == component_id]
        require(len(matches) == 1, "UNKNOWN_COMPONENT")
        point, kind = matches[0], "marker"
    else:
        require(o.stop_evidence == "observed" and len(o.stops) == 1
                and o.line_source in ("local_ink", "selected_path"), "AMBIGUOUS_STOP")
        point, kind = o.stops[0], "stop"
    return Visit(visit_id=visit_id, frame_id=o.frame_id, capture_ms=o.capture_ms,
                 kind=kind, confidence=point.confidence, color=point.color)


def record_arrival(graph, run, via, observation, route_fix, outcome, *,
                   visit_id, node_id, revisit_of=None):
    """Single-line stop. Join the final 5A frame, 5B fix and terminal event."""
    require(outcome is not None and route_fix is not None, "UNCONFIRMED_ARRIVAL")
    point = candidate(run, observation, visit_id)
    plan = outcome.plan
    leg = plan.leg
    ids(outcome.stop_request_id, outcome.event_id, leg.mission_id)
    require(outcome.type == "COMPLETED" and outcome.reason == "DESTINATION_REACHED"
            and outcome.zero_confirmed is True
            and outcome.event_id == outcome.stop_request_id + ":MOVE_TO_AREA",
            "UNCONFIRMED_ARRIVAL")
    require((leg.boot_id, leg.run_id, leg.environment_id, leg.map_version,
             leg.segment_id, leg.direction) ==
            (run.boot_id, run.run_id, run.environment_id, run.map_version,
             via.segment_id, via.direction) and via.turn is None, "LEG_MISMATCH")
    require(route_fix.leg == leg and route_fix.single_line_confirmed is True
            and (route_fix.frame_id, route_fix.capture_ms) == (point.frame_id, point.capture_ms)
            and 0 <= outcome.occurred_ms - point.capture_ms < 500
            and len(route_fix.matches) == 1, "FIX_MISMATCH")
    match = route_fix.matches[0]
    stop = observation.stops[0]
    require((match.area_id, match.stop_id, match.support_components) ==
            (plan.area_id, plan.stop_id, stop.support_components)
            and stop.motion == "approaching" and 140 <= stop.center_px[1] < 165
            and stop.confidence >= MIN_CONFIDENCE, "STOP_MISMATCH")
    visit = replace(point, node_id=node_id, revisit_of=revisit_of, area_id=match.area_id,
                    stop_id=match.stop_id, match_ref=leg.mission_id)
    return graph.observe(run, visit, replace(via, arrival_ref=outcome.event_id))


def record_branch(graph, run, via, samples, target):
    """Bind (Frame, Selection) history to an observed junction departure."""
    junction = graph.previous(run)
    require(junction is not None and junction.kind == "junction"
            and via.from_visit == junction.visit_id and via.turn in TURNS
            and via.arrival_ref is None, "INVALID_BRANCH")
    phases = []
    last = None
    for frame, result in samples:
        uint(frame.frame_id, frame.capture_ms)
        require(frame.boot_id == run.boot_id, "BOOT_MISMATCH")
        if last is None:
            require((frame.frame_id, frame.capture_ms) ==
                    (junction.frame_id, junction.capture_ms), "FRAME_MISMATCH")
        else:
            require(frame.frame_id > last.frame_id and 0 < frame.capture_ms - last.capture_ms < 200
                    and frame.capture_ms - junction.capture_ms < 1500, "DISCONTINUITY")
        if result.phase == "SELECTED":
            require(result.selected in result.candidates and result.selected is not None
                    and result.selected.direction == via.turn, "WRONG_TURN")
        phases.append(result.phase)
        last = frame
    require(len(phases) >= 6 and phases[:2] == ["ENTRY", "CONFIRMED"]
            and all(p == "SELECTED" for p in phases[2:-3])
            and phases[-3:] == ["REACQUIRING", "REACQUIRING", "REACQUIRED"],
            "UNCONFIRMED_EXIT")
    require(target.frame_id >= last.frame_id and target.capture_ms >= last.capture_ms,
            "PREMATURE_EXIT")
    ref = f"{run.boot_id}/{junction.frame_id}-{last.frame_id}/{via.turn}"
    return graph.observe(run, target, replace(via, branch_ref=ref))
