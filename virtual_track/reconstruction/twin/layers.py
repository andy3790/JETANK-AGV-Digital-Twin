"""Detached display layers in the 1D viewer's pixel coordinates."""
import base64
import math

import cv2
import numpy as np

from ..geometry import pixels_to_body

SIZE = 560
SPAN = 2.4


def point(x, y):
    return [(SIZE - 1) / 2 - v * SIZE / SPAN for v in (y, x)]


def encode(image, suffix=".png"):
    ok, buf = cv2.imencode(suffix, image)
    if not ok:
        raise ValueError("image encoding")
    return base64.b64encode(buf).decode("ascii")


def runs(mask):
    """Horizontal strips, including single-pixel evidence. Never span a hole."""
    padded = np.pad(mask.astype(bool), ((0, 0), (1, 1)))
    y, ends = np.nonzero(padded[:, 1:] != padded[:, :-1])
    return np.column_stack((ends[::2], y[::2], ends[1::2] - ends[::2])).tolist()


def contours(mask):
    edges, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                cv2.CHAIN_APPROX_SIMPLE)
    return [cv2.approxPolyDP(c, 1, True).reshape(-1, 2).tolist()
            for c in edges if cv2.contourArea(c) >= 3]


def polygons(observation, pose):
    yaw = pose["yaw_rad"]
    c, s = math.cos(yaw), math.sin(yaw)
    for area in observation["areas"]:
        rings = []
        for outline in [area["outline_px"], *area.get("holes_px", [])]:
            xy, valid = pixels_to_body(outline)
            if len(xy) < 3 or not valid.all():
                break
            world = xy @ np.array([[c, s], [-s, c]]) + [pose["x_W"], pose["y_W"]]
            ring = [point(x, y) for x, y in world]
            if np.min(ring) < 0 or np.max(ring) >= SIZE:
                break
            rings.append(ring)
        else:
            yield dict(rings=rings, stable=area["stable"] is True,
                       component=area["component_id"], frame=observation["frame_id"])


def layers(viewer, areas):
    texture = np.dstack((viewer.texture, viewer.observed.astype(np.uint8) * 255))
    dark = cv2.inRange(viewer.texture, (0, 0, 0), (72, 72, 72)) != 0
    view = cv2.morphologyEx(viewer.current_view.astype(np.uint8), cv2.MORPH_CLOSE,
                            np.ones((3, 3), np.uint8))
    return dict(texture=encode(texture), ink=runs(viewer.observed & (dark | viewer.centerline)),
                trace=runs(viewer.trajectory), fov=contours(view), areas=list(areas),
                candidates=contours(viewer.marker_candidates > 0))


def navigation(graph, plan, state, registered):
    """7A view and optional unapproved preview. No inference from visit order."""
    if (graph.get("schema") != "navigation/view/1"
            or any(graph[k] != state[k] for k in ("environment_id", "map_version"))
            or type(graph["revision"]) is not int):
        raise ValueError("map mismatch")
    nodes, stops = {}, []
    for n in graph["nodes"]:
        xy = n["xy_W"]
        pos = None
        if registered and n.get("registration_ref") == registered and xy is not None and len(xy) == 2 and all(
                type(v) in (int, float) and math.isfinite(v) and abs(v) < SPAN / 2 for v in xy):
            pos = point(*xy)
        nodes[n["node_id"]] = pos
        if n["matched"] is True and n["kind"] == "stop" and n["stop_id"] and n["area_id"]:
            stops.append(dict(stop=n["stop_id"], area=n["area_id"], point=pos))
    edges = {}
    for e in graph["segments"]:
        status = ("blocked" if e["blocked"] else "ambiguous" if e["ambiguous"]
                  else "available" if e["verified"] and e["available"] else "candidate")
        edges[e["segment_id"]] = dict(id=e["segment_id"], start=e["start"], end=e["end"],
                                      direction=e["direction"], status=status,
                                      a=nodes[e["start"]], b=nodes[e["end"]])
    route = []
    if (plan and plan.get("schema") == "navigation/preview/1" and plan.get("approved") is False
            and all(plan.get(k) == graph[k] for k in ("revision", "source"))
            and all(plan.get(k) == state[k] for k in
                    ("environment_id", "map_version", "run_id", "boot_id"))
            and any(n["stop"] == plan["stop_id"] for n in stops)):
        for step in plan["segments"]:
            edge = edges.get(step["segment_id"])
            if (not edge or edge["status"] != "available"
                    or any(step[k] != edge[k] for k in ("start", "end", "direction"))
                    or route and edges[route[-1]]["end"] != step["start"]):
                route.clear()
                break
            route.append(edge["id"])
        if route and plan["segments"][-1]["stop_id"] != plan["stop_id"]:
            route.clear()
    return dict(stops=stops, edges=list(edges.values()), route=route,
                revision=graph["revision"], source=graph["source"])
