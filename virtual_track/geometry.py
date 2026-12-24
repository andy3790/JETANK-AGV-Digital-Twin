"""Deterministic scene sampling and conservative 2D swept-footprint labels.

Metres, right-handed world coordinates, robot +X forward, +Y left, +Z up.
This is a scene sampler and kinematic geometry model, not track physics.
Only Python's standard library is needed by this module and its tests.
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path
from reference_map import map_layout

SCENARIOS = ("on_track", "left_departure", "right_departure", "heading_error",
             "reverse", "lost", "obstacle", "black_distractor")


def load_config(path=None):
    config = json.loads(Path(path or Path(__file__).with_name("config.json")).read_text(encoding="utf-8"))
    w, h = config["image"]["width"], config["image"]["height"]
    if not (32 <= w <= 2048 and 32 <= h <= 2048):
        raise ValueError("Image width and height must be between 32 and 2048.")
    camera = config["camera"]
    if not (30 <= camera["horizontal_fov_deg"] <= 170 and 0 < camera["height_m"]):
        raise ValueError("Camera FOV must be 30..130 degrees and height must be positive.")
    if not config["scenarios"] or any(s not in SCENARIOS for s in config["scenarios"]):
        raise ValueError("Unknown or empty scenario list.")
    if not config["split_cycle"] or any(s not in ("train", "val", "test") for s in config["split_cycle"]):
        raise ValueError("split_cycle must contain train, val or test.")
    if config["labels"]["sweep_step_m"] <= 0 or config["labels"]["sweep_distance_m"] <= 0:
        raise ValueError("Sweep distance and step must be positive.")
    return config


def wrap(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


def track_points(config, rng):
    t = config["track"]
    lo, hi = config["randomization"]["track_scale_range"]
    rx, ry = t["radius_x_m"] * rng.uniform(lo, hi), t["radius_y_m"] * rng.uniform(lo, hi)
    wobble, phase, rotation = rng.uniform(0.03, 0.13), rng.uniform(0, 2*math.pi), rng.uniform(-0.3, 0.3)
    points = []
    for i in range(t["samples"]):
        a = 2 * math.pi * i / t["samples"]
        x = rx * math.cos(a) + wobble * math.sin(3*a + phase)
        y = ry * math.sin(a) + wobble * math.cos(2*a + phase)
        points.append([x*math.cos(rotation)-y*math.sin(rotation), x*math.sin(rotation)+y*math.cos(rotation)])
    return points


def random_cycle(config, rng):
    """A seeded, non-crossing radial loop with independently varied bends."""
    samples = config["track"]["samples"]
    rx, ry = rng.uniform(.48, .66), rng.uniform(.45, .62)
    rotation = rng.uniform(-math.pi, math.pi)
    bend = [(2, rng.uniform(.04, .105), rng.random() * math.tau),
            (3, rng.uniform(.018, .040), rng.random() * math.tau),
            (4, rng.uniform(.004, .012), rng.random() * math.tau)]
    c, s = math.cos(rotation), math.sin(rotation)
    points = []
    for i in range(samples):
        a = math.tau * i / samples
        radius = 1 + sum(magnitude * math.sin(order * a + phase) for order, magnitude, phase in bend)
        x, y = radius * rx * math.cos(a), radius * ry * math.sin(a)
        points.append([c * x - s * y, s * x + c * y])
    return points


def tangent(points, index):
    a, b = points[(index-1) % len(points)], points[(index+1) % len(points)]
    return math.atan2(b[1]-a[1], b[0]-a[0])


def nearest_path(points, xy):
    best = None
    for i, a in enumerate(points):
        b = points[(i+1) % len(points)]
        dx, dy = b[0]-a[0], b[1]-a[1]
        if dx*dx+dy*dy < 1e-16:
            continue
        t = max(0.0, min(1.0, ((xy[0]-a[0])*dx+(xy[1]-a[1])*dy)/(dx*dx+dy*dy)))
        q = [a[0]+t*dx, a[1]+t*dy]
        dist = math.hypot(xy[0]-q[0], xy[1]-q[1])
        if best is None or dist < best[0]:
            heading = math.atan2(dy, dx)
            signed = -(xy[0]-q[0])*math.sin(heading)+(xy[1]-q[1])*math.cos(heading)
            best = (dist, i, t, q, heading, signed)
    return best


def advance_path(points, segment, fraction, distance):
    i, f = segment, fraction
    for _ in range(len(points) + 1):
        a, b = points[i], points[(i+1) % len(points)]
        length = math.hypot(b[0]-a[0], b[1]-a[1])
        if length < 1e-8:
            i, f = (i+1) % len(points), 0
            continue
        remaining = (1-f)*length
        if distance <= remaining:
            t = f + distance/length
            return [a[0]+t*(b[0]-a[0]), a[1]+t*(b[1]-a[1]), 0.003]
        distance -= remaining
        i, f = (i+1) % len(points), 0
    raise ValueError("Lookahead exceeds track circumference.")


def route_targets(points, pose, distances, policy=None):
    """Choose either traversal using heading, never the polyline storage order.

    Tiny advances in both directions also handle a closest point at a vertex.
    The legacy policy keeps stored-order targets for existing datasets/models.
    """
    policy = policy or {"mode": "stored_order"}
    nearest = nearest_path(points, [pose["x"], pose["y"]])
    index, fraction = nearest[1:3]
    preference = math.cos(pose["yaw"] - nearest[4])
    sign = 1
    if policy["mode"] == "heading_aligned":
        reverse = list(reversed(points))
        reverse_index, reverse_fraction = (len(points)-2-index) % len(points), 1-fraction
        probes = [advance_path(points, index, fraction, policy["probe_m"]),
                  advance_path(reverse, reverse_index, reverse_fraction, policy["probe_m"])]
        scores = []
        for point in probes:
            dx, dy = point[0]-nearest[3][0], point[1]-nearest[3][1]
            scores.append((dx*math.cos(pose["yaw"])+dy*math.sin(pose["yaw"]))/max(math.hypot(dx,dy),1e-12))
        preference = (scores[0]-scores[1])/2
        threshold = policy["min_heading_preference"]
        if abs(preference) < threshold or max(scores) < threshold:
            return None, 0, preference
        if preference < 0:
            points, index, fraction = reverse, reverse_index, reverse_fraction
            sign = -1
    elif policy["mode"] != "stored_order":
        raise ValueError("Unsupported route direction policy")
    return [advance_path(points, index, fraction, d) for d in distances], sign, preference


def corners(x, y, yaw, length, width):
    c, s = math.cos(yaw), math.sin(yaw)
    return [(x+c*a-s*b, y+s*a+c*b) for a,b in
            ((-length/2,-width/2), (length/2,-width/2), (length/2,width/2), (-length/2,width/2))]


def polygons_intersect(a, b):
    for poly in (a, b):
        for p, q in zip(poly, poly[1:]+poly[:1]):
            axis = (-(q[1]-p[1]), q[0]-p[0])
            pa = [v[0]*axis[0]+v[1]*axis[1] for v in a]
            pb = [v[0]*axis[0]+v[1]*axis[1] for v in b]
            if max(pa) < min(pb) or max(pb) < min(pa):
                return False
    return True


def collides(pose, objects, robot, extra_margin=0.0):
    length = robot["length_m"]+2*extra_margin
    width = robot["width_m"]+2*extra_margin
    rect = corners(pose["x"], pose["y"], pose["yaw"], length, width)
    for obj in objects:
        if not obj.get("collidable", True):
            continue
        if obj["shape"] in ("cylinder", "sphere"):
            dx, dy = obj["x"]-pose["x"], obj["y"]-pose["y"]
            c, s = math.cos(pose["yaw"]), math.sin(pose["yaw"])
            local_x, local_y = c*dx+s*dy, -s*dx+c*dy
            ex, ey = max(abs(local_x)-length/2, 0), max(abs(local_y)-width/2, 0)
            if ex*ex+ey*ey <= obj["radius"]**2:
                return True
        elif polygons_intersect(rect, corners(obj["x"], obj["y"], obj.get("yaw",0), obj["length"], obj["width"])):
            return True
    return False


def initial_pose_clear(pose,objects,config,camera=None):
    """Keep generated starting bodies and the forward camera out of solids."""
    if collides(pose,objects,config['robot'],.005):return False
    cam=camera or config['camera'];c,s=math.cos(pose['yaw']),math.sin(pose['yaw'])
    camera_pose={'x':pose['x']+cam['forward_offset_m']*c-cam['lateral_offset_m']*s,
                 'y':pose['y']+cam['forward_offset_m']*s+cam['lateral_offset_m']*c,'yaw':pose['yaw']}
    at_camera_height=[o for o in objects if o.get('height',2*o.get('radius',0))>=cam['height_m']-.012]
    return not collides(camera_pose,at_camera_height,{'length_m':.024,'width_m':.025})


def swept_actions(pose, objects, config):
    """Free means this finite candidate arc is clear, not global navigability."""
    labels, robot = config["labels"], config["robot"]
    distance = labels["sweep_distance_m"]
    count = max(2, math.ceil(distance/labels["sweep_step_m"]))
    result = {}
    for name, total_yaw in (("left", math.radians(labels["sweep_turn_deg"])), ("straight", 0.0), ("right", -math.radians(labels["sweep_turn_deg"]))):
        clear = True
        for step in range(count+1):
            t = step/count
            if abs(total_yaw) < 1e-8:
                dx, dy = distance*t, 0
            else:
                radius = distance/total_yaw
                dx, dy = radius*math.sin(total_yaw*t), radius*(1-math.cos(total_yaw*t))
            yaw = pose["yaw"]
            sample = {"x": pose["x"]+dx*math.cos(yaw)-dy*math.sin(yaw),
                      "y": pose["y"]+dx*math.sin(yaw)+dy*math.cos(yaw), "yaw": yaw+total_yaw*t}
            # Inflate by half a step to make the discrete sweep conservative.
            radius_body = math.hypot(robot["length_m"],robot["width_m"])/2
            half_step_bound = (distance+abs(total_yaw)*radius_body)/count/2
            if collides(sample, objects, robot, robot["clearance_margin_m"]+half_step_bound):
                clear = False
                break
        result[name] = clear
    return result


def sample_layout(config, seed):
    rng = random.Random(seed)
    camera = dict(config["camera"])
    r = config["randomization"]
    camera["height_m"] += rng.uniform(-r["camera_height_jitter_m"], r["camera_height_jitter_m"])
    camera["pitch_down_deg"] += rng.uniform(-r["camera_pitch_jitter_deg"], r["camera_pitch_jitter_deg"])
    camera["horizontal_fov_deg"] += rng.uniform(-r["fov_jitter_deg"], r["fov_jitter_deg"])
    reference = map_layout(config["track"]["map_side_m"],config['track'].get('path_file')) if config["track"].get("type") == "reference_square" else None
    cycle = config["track"].get("type") == "random_cycle"
    route_id = config["track"]["routes"][seed%len(config["track"]["routes"])] if reference or cycle else "procedural"
    sampled_width = rng.uniform(*r['line_width_range_m'])
    points = reference["routes"][route_id] if reference else (random_cycle(config, rng) if cycle else track_points(config, rng))
    return {"layout_seed": seed, "points": points,
            "route_id": route_id, "reference_map": reference,
            "line_width": config['track']['line_width_m'] if reference else sampled_width, "camera": camera,
            "floor_color": [rng.uniform(0.70,0.80)]*3,
            "light_energy": rng.uniform(110,190), "sun_energy": rng.uniform(0.35,0.8),
            "sun_rotation": [rng.uniform(0.2,0.65), rng.uniform(-0.6,0.6), rng.uniform(-math.pi,math.pi)],
            "noise_scale": rng.uniform(3,12),
            "illumination_gain":random.Random(seed+73091).uniform(*r.get('illumination_gain_range',[1.,1.]))}


def sample_frame(config, layout, scenario, seed):
    if scenario not in SCENARIOS:
        raise ValueError("Unknown scenario: "+scenario)
    rng, points = random.Random(seed), layout["points"]
    index = rng.randrange(len(points))
    heading = tangent(points, index)
    lateral, yaw_error = rng.uniform(-0.035,0.035), rng.uniform(-0.10,0.10)
    if scenario == "left_departure":
        lateral, yaw_error = rng.uniform(0.13,0.23), rng.uniform(-0.3,0.3)
    elif scenario == "right_departure":
        lateral, yaw_error = rng.uniform(-0.23,-0.13), rng.uniform(-0.3,0.3)
    elif scenario == "heading_error":
        yaw_error = rng.choice([-1,1])*rng.uniform(0.55,1.10)
    elif scenario == "reverse":
        yaw_error = math.pi+rng.uniform(-0.15,0.15)
    elif scenario == "lost":
        lateral = -rng.uniform(0.6,0.9)  # outward from the CCW closed route
        yaw_error = -math.pi/2+rng.uniform(-0.15,0.15)
    p = points[index]
    pose = {"x": p[0]-lateral*math.sin(heading), "y": p[1]+lateral*math.cos(heading), "yaw": wrap(heading+yaw_error)}
    if scenario in ('left_departure','right_departure'):
        sign=1 if scenario=='left_departure' else -1
        for attempt in range(256):
            error=nearest_path(points,[pose['x'],pose['y']])[5]
            if error*sign>config['track']['off_track_threshold_m']+.005:
                break
            index=rng.randrange(len(points));heading=tangent(points,index)
            lateral=sign*rng.uniform(.13,.23);p=points[index]
            pose={'x':p[0]-lateral*math.sin(heading),'y':p[1]+lateral*math.cos(heading),'yaw':wrap(heading+yaw_error)}
        else:
            raise ValueError('Could not sample requested departure side on this route')
    objects = []
    colors = [[0.025,0.025,0.03],[0.04,0.42,0.32],[0.65,0.23,0.055],[0.52,0.05,0.07],[0.035,0.18,0.65],[0.78,0.76,0.68]]
    def obstacle(x, y, black=False, shape=None):
        kind = shape or rng.choice(["box","cylinder","sphere","board"])
        radius = rng.uniform(0.035,0.07)
        return {"name": "obstacle_%02d" % len(objects), "shape": kind, "x": x, "y": y,
                "yaw": rng.uniform(-math.pi,math.pi), "length": rng.uniform(0.06,0.16),
                "width": rng.uniform(0.05,0.14) if kind != "board" else 0.015,
                "height": 2*radius if kind == "sphere" else rng.uniform(0.10,0.25),
                "radius": radius, "color": colors[0] if black else rng.choice(colors), "collidable": True}
    if scenario == "obstacle":
        # A real obstruction ahead; exact free/blocked class is computed, never assigned by scenario name.
        d = rng.uniform(0.25,0.34)
        objects.append(obstacle(pose["x"]+d*math.cos(pose["yaw"]),pose["y"]+d*math.sin(pose["yaw"])))
    if scenario == "black_distractor":
        for offset in (-0.24,0.24):
            d = rng.uniform(0.23,0.40)
            x = pose["x"]+d*math.cos(pose["yaw"])-offset*math.sin(pose["yaw"])
            y = pose["y"]+d*math.sin(pose["yaw"])+offset*math.cos(pose["yaw"])
            objects.append(obstacle(x,y,True))
        # Flat black decoy is visible but does not physically block the robot.
        d, offset = 0.32, rng.choice([-0.18,0.18])
        objects.append({"name":"black_decoy","shape":"box", "x":pose["x"]+d*math.cos(pose["yaw"])-offset*math.sin(pose["yaw"]),
                        "y":pose["y"]+d*math.sin(pose["yaw"])+offset*math.cos(pose["yaw"]), "yaw":pose["yaw"]+0.5,
                        "length":0.24,"width":0.065,"height":0.004,"color":colors[0],"collidable":False})
    target_count = rng.randint(*config["randomization"]["obstacle_count"])
    for _ in range(80):
        if len(objects) >= target_count:
            break
        extent = config["track"].get("map_side_m",2.0)*0.70
        obj = obstacle(rng.uniform(-extent,extent),rng.uniform(-extent,extent))
        if not collides(pose,[obj],config["robot"],0.10):
            objects.append(obj)
    # Never create a frame with the physical body initially penetrating an obstacle.
    objects = [o for o in objects if not collides(pose,[o],config["robot"],0.005)]
    return {"seed": seed,"scenario":scenario,"pose":pose,"objects":objects,"layout":layout}
