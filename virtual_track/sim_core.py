"""RGB/ego-motion policy adapter and deterministic evaluation; no Blender/hardware imports."""
import copy
import html
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
EVALUATION_VERSION = "unique-forward-route-coverage-v2"
BIDIRECTIONAL_EVALUATION_VERSION = "unique-initial-travel-direction-coverage-v3"
sys.path.insert(0, str(ROOT.parent / "mobilenetv2_tools"))
sys.path.insert(0, str(ROOT.parent))
from baseline_training.contract import contract as legacy_contract
from jetank_ml.common import action_conditioned, digest, file_hash, pixel_waypoints, write_json
from jetank_ml.controller import MotionSupervisor, select_candidate, stop
from drive_model import integrate, velocity_commands
import outcomes
from geometry import collides, nearest_path, wrap


def validate_config(config, spec, route_id):
    if route_id != spec["route_id"]:
        raise ValueError("Scene route must match model route: " + spec["route_id"])
    if (config["image"]["width"], config["image"]["height"]) != (224, 224):
        raise ValueError("Simulation requires the model's full-frame 224x224 RGB camera")
    if config["camera"].get("projection") != "opencv_fisheye":
        raise ValueError("Simulation camera must retain the fisheye model")
    if spec.get("schema_version") == "jetank-legacy-image-v1":
        if spec != legacy_contract():
            raise ValueError("Unsupported legacy image-space policy")
        return  # No metric labels / body geometry were used by this baseline.
    for key in ("length_m", "width_m", "height_m"):
        if not math.isclose(config["robot"][key], spec["robot"][key], abs_tol=1e-6):
            raise ValueError("Robot/model geometry mismatch: " + key)
    if action_conditioned(spec):
        if not math.isclose(config["drive"]["time_constant_s"], spec["motion"]["time_constant_s"], abs_tol=1e-8):
            raise ValueError("Simulation response differs from motion label contract")
        return
    for key, expected in (("sweep_distance_m", spec["paths"]["distance_m"]),
                          ("sweep_turn_deg", spec["paths"]["turn_deg"])):
        if not math.isclose(config["labels"][key], expected, abs_tol=1e-6):
            raise ValueError("Candidate path mismatch: " + key)


def pursuit_yaw(points, weights, camera, speed):
    """Aim at the back-projected road center using only simulated camera calibration."""
    from jetank_ml.camera import pixels_to_ground
    from path_tracking import pursuit

    ground = pixels_to_ground(points, camera)
    return pursuit(np.average(ground, axis=0, weights=weights), speed)


def choose_sim(outputs, spec, drive, speed=.12, motions=None, supervisor=None, *, center_camera=None,
               visual_path=None, rgb=None, line_assist=False):
    """No pose, route, obstacles or other ground truth enters the policy."""
    if not math.isfinite(speed) or not 0 < speed <= .25:
        raise ValueError("Simulation speed must be in (0, 0.25] m/s")
    if spec.get("schema_version") == "jetank-legacy-image-v1":
        return choose_legacy(outputs, spec, drive, speed)
    if action_conditioned(spec):
        if supervisor is None:
            return stop("motion_supervisor_required")
        from jetank_ml.motion import validate as validate_motions
        try:
            a = validate_motions(np.asarray(motions)[None], spec, 1)[0]
        except (ValueError, TypeError):
            return stop("invalid_motion_input")
        half = drive["effective_track_separation_m"]/2
        allowed = ((abs(a[:,0]-a[:,1]*half) <= drive["max_track_speed_m_s"]*drive["left_gain"]+1e-6)
                   & (abs(a[:,0]+a[:,1]*half) <= drive["max_track_speed_m_s"]*drive["right_gain"]+1e-6))
        yaw_target = None
        if center_camera is not None or visual_path is not None:
            forward = a[allowed & (a[:, 0] > 0) & (a[:, 0] <= speed), 0]
            if forward.size:
                crawl = float(forward.min())
                if visual_path is not None:
                    yaw_target = lambda points, weights: visual_path.steering(rgb, points, weights, crawl)
                else:
                    yaw_target = lambda points, weights: pursuit_yaw(points, weights, center_camera, crawl)
        if line_assist:
            from line_assist import steering_mask
            compatible, target = steering_mask(outputs, spec, a)
            allowed &= compatible
            yaw_target = lambda points, weights: target
        selected = select_candidate(outputs, spec, motions, speed, allowed, yaw_target=yaw_target)
        if selected["action"] == "stop":
            return selected
        left, right = velocity_commands(selected["speed_mps"], selected["yaw_rate_rps"], drive)
        return supervisor.filter(dict(selected, left_pwm=left, right_pwm=right))
    selected = select_candidate(outputs, spec)
    if selected["action"] == "stop":
        return selected
    k = selected["curvature_per_m"]
    recovering = (abs(selected["near_lateral_px"]) > spec["pixel_control"]["recovery_lateral_px"]
                  if pixel_waypoints(spec) else abs(selected["near_lateral_m"]) > .10)
    v = min(speed, .07 if recovering else (.09 if k else speed))
    left, right = velocity_commands(v, v * k, drive)
    # This adapter uses only the declared virtual drivetrain. Hardware validation
    # remains in controller.choose(), which is never invoked by the simulator.
    return {"action": selected["action"], "reason": "recovery" if recovering else "tracking",
            "curvature_per_m": k, "speed_mps": v, "yaw_rate_rps": v * k,
            "left_pwm": left, "right_pwm": right}


def choose_legacy(outputs, spec, drive, speed):
    """Original image-point steering, rescaled to virtual speed; blocked means stop.

    This has no directional clearance or road visibility head. In particular,
    do not invent left/right labels from the original binary classification.
    """
    if spec != legacy_contract():
        raise ValueError("Unsupported legacy image-space policy")
    if len(outputs) != 2 or any(np.asarray(o).shape != (1, 2) for o in outputs):
        return stop("invalid_output_shape")
    if any(not np.isfinite(o).all() for o in outputs):
        return stop("invalid_output")
    logits, xy = np.asarray(outputs[0])[0], np.asarray(outputs[1])[0]
    probabilities = np.exp(logits - logits.max())
    blocked = float(probabilities[0] / probabilities.sum())
    if blocked >= spec["controller"]["blocked_threshold"]:
        return dict(stop("legacy_blocked"), blocked_probability=blocked)
    if np.any(np.abs(xy) > 1.):
        return stop("legacy_point_outside_image")
    x, y = float(xy[0]), (.5 - float(xy[1])) / 2
    if y <= 0:
        return stop("legacy_point_not_forward")
    angle = math.atan2(x, y)
    ctrl = spec["controller"]
    # Original left=throttle+gain*angle, right=throttle-gain*angle.
    # Normalize their difference to the requested virtual m/s, not real motor PWM.
    turn = -2 * speed * ctrl["steering_gain"] * angle / (ctrl["reference_throttle"] * drive["effective_track_separation_m"])
    left, right = velocity_commands(speed, turn, drive)
    action = "straight" if abs(angle) < .03 else ("right" if angle > 0 else "left")
    return {"action": action, "reason": "legacy_image_point", "speed_mps": speed,
            "yaw_rate_rps": turn, "left_pwm": left, "right_pwm": right,
            "blocked_probability": blocked, "image_point": xy.tolist()}


class Episode:
    def __init__(self, frame, config, obstacles, seconds=60., dt=.1, stall_seconds=8., bidirectional=False, motion_spec=None):
        if not all(math.isfinite(v) and v > 0 for v in (seconds, dt, stall_seconds)) or dt > .25:
            raise ValueError("Positive durations and control dt <= 0.25 seconds are required")
        self.frame, self.config = copy.deepcopy(frame), copy.deepcopy(config)
        self.pose = dict(frame["pose"])
        self.obstacles = copy.deepcopy(obstacles)
        self.points = frame["layout"]["points"]
        self.lengths = [math.dist(a, b) for a, b in zip(self.points, self.points[1:] + self.points[:1])]
        self.cumulative = np.r_[0., np.cumsum(self.lengths)]
        self.route_length = float(self.cumulative[-1])
        if self.route_length <= .01:
            raise ValueError("Evaluation route is empty or degenerate")
        self.seconds, self.dt, self.stall_seconds = seconds, dt, stall_seconds
        # Evaluation only. Never pass the selected route/direction to the policy.
        self.route_direction = None if bidirectional else 1
        self.evaluation_version = BIDIRECTIONAL_EVALUATION_VERSION if bidirectional else EVALUATION_VERSION
        self.velocities = (0., 0.)
        self.motion_supervisor = MotionSupervisor(motion_spec) if motion_spec and action_conditioned(motion_spec) else None
        self.time = self.distance = self.progress = self.off_time = self.error_integral = 0.
        self.covered = np.zeros(512, dtype=bool)
        self.coverage_anchor = 0
        self.coverage_anchor_time = 0.
        self.max_error = self.nearest()[0]
        self.off = self.max_error > config["track"]["off_track_threshold_m"]
        self.started_off = self.off
        self.off_events = int(self.off)
        self.recovered = False
        self.on_time = 0.
        self.motion_anchor = self.anchor_time = 0.
        self.steps = self.stops = 0
        self.reasons = Counter()
        self.inference_ms = []
        self.termination = "collision" if collides(self.pose, self.obstacles, config["robot"]) else None
        self.collision_pose = dict(self.pose) if self.termination else None
        self.contacts = int(self.collision_pose is not None)
        self.passed_at = None
        self.start_position = self.route_position(self.nearest())
        self.policy = None

    def inference_state(self, spec):
        if not action_conditioned(spec):
            return None
        left, right = self.velocities
        return [(left+right)/2, (right-left)/self.config["drive"]["effective_track_separation_m"]]

    def nearest(self):
        return nearest_path(self.points, [self.pose["x"], self.pose["y"]])

    def route_position(self, nearest):
        return float(self.cumulative[nearest[1]] + self.lengths[nearest[1]] * nearest[2])

    def cover_forward(self, start, distance):
        """Count each route cell once, including a forward crossing of its seam."""
        if distance <= 0:
            return
        start %= self.route_length
        end = start + distance
        def mark(a, b):
            lo = min(len(self.covered) - 1, int(a / self.route_length * len(self.covered)))
            hi = min(len(self.covered) - 1, int(b / self.route_length * len(self.covered)))
            self.covered[lo:hi + 1] = True
        mark(start, min(end, self.route_length))
        if end > self.route_length:
            mark(0., end - self.route_length)
        count = int(self.covered.sum())
        if count - self.coverage_anchor >= max(1, math.ceil(.01 / self.route_length * len(self.covered))):
            self.coverage_anchor, self.coverage_anchor_time = count, self.time

    def check_route(self):
        if self.progress >= self.route_length and self.covered.mean() >= .99:
            self.termination = "lap_complete"

    def advance(self, command, inference_ms=0.):
        if self.termination:
            raise ValueError("Episode has already ended")
        if self.motion_supervisor:
            command = self.motion_supervisor.filter(command)
        if not all(math.isfinite(command[k]) and abs(command[k]) <= 1 for k in ("left_pwm", "right_pwm")):
            raise ValueError("Invalid simulation motor command")
        before = dict(self.pose)
        duration = min(self.dt, self.seconds - self.time, command.get("execute_s", self.dt))
        remaining = duration
        while remaining > 1e-9:
            h = min(.01, remaining)
            near_before = self.nearest()
            candidate, velocities = integrate(self.pose, self.velocities, command["left_pwm"], command["right_pwm"], h, self.config["drive"])
            self.time += h
            remaining -= h
            # Detect at physics substeps. An intercepted collision is a failure,
            # never reported as successful avoidance or silently clamped away.
            if collides(candidate, self.obstacles, self.config["robot"]):
                self.termination = "collision"
                self.contacts += 1
                if self.collision_pose is None:
                    self.collision_pose = dict(candidate)
                self.error_integral += h * near_before[0]
                self.off_time += h * self.off
                self.velocities = (0., 0.)
                break
            traveled = math.hypot(candidate["x"] - self.pose["x"], candidate["y"] - self.pose["y"])
            self.pose, self.velocities = candidate, velocities
            if self.motion_supervisor:
                left_v, right_v = velocities
                self.motion_supervisor.observe(command, (left_v+right_v)/2,
                    (right_v-left_v)/self.config["drive"]["effective_track_separation_m"], h)
            self.distance += traveled
            near = self.nearest()
            error = near[0]
            off = error > self.config["track"]["off_track_threshold_m"]
            self.off_events += int(off and not self.off)
            self.off = off
            self.off_time += h * off
            self.error_integral += h * error
            self.max_error = max(self.max_error, error)
            self.on_time = 0. if off else self.on_time + h
            self.recovered |= self.started_off and self.on_time >= .5
            delta = (self.route_position(near) - self.route_position(near_before) + self.route_length / 2) % self.route_length - self.route_length / 2
            # Do not credit route shortcuts, crossings or distance while off-road.
            if not off and near_before[0] <= self.config["track"]["off_track_threshold_m"] and abs(delta) <= traveled * 3 + .001:
                if self.route_direction is None and abs(delta) > 1e-6:
                    self.route_direction = 1 if delta > 0 else -1
                if self.route_direction is not None:
                    self.progress += delta * self.route_direction
                    self.cover_forward(self.route_position(near_before) * self.route_direction, delta * self.route_direction)
            self.check_route()
            if self.termination:
                break
        # Score passage after motion, never as input to steering. Require the
        # rear of the body to clear the object's far edge and the car to be on route.
        trial = self.frame.get("placement")
        if trial and self.passed_at is None and self.route_direction and self.on_time >= .3 and not self.off:
            obj = self.frame["objects"][0]
            bound = (obj["radius"] if obj["shape"] in ("sphere","cylinder")
                     else math.hypot(obj["length"],obj["width"])/2)
            rear = self.config["robot"]["length_m"]/2
            delta = self.route_direction*(self.route_position(self.nearest()) - self.start_position)
            along = (delta + self.route_length/2) % self.route_length - self.route_length/2
            # Nearest-route projection can jump around a tight turn. Also
            # require the whole obstacle behind the vehicle's rear plane.
            behind = ((self.pose["x"]-obj["x"])*math.cos(self.pose["yaw"])
                      + (self.pose["y"]-obj["y"])*math.sin(self.pose["yaw"]))
            if (along > trial["along_m"] + rear + bound and behind > rear+bound
                    and self.termination != "collision"):
                self.passed_at = self.time
        self.steps += 1
        self.stops += int(command["action"] == "stop")
        self.reasons[command["reason"]] += 1
        self.inference_ms.append(float(inference_ms))
        if self.distance - self.motion_anchor >= .01:
            self.motion_anchor, self.anchor_time = self.distance, self.time
        if not self.termination and self.time - self.anchor_time >= self.stall_seconds - 1e-8:
            self.termination = "stalled"
        # A bounded reverse cannot increase forward coverage. Keep the independent
        # 1 cm movement watchdog running and freeze only the new-coverage clock.
        if self.policy and self.policy.phase == "back":
            self.coverage_anchor_time = min(self.time, self.coverage_anchor_time + duration-remaining)
        if not self.termination and self.time - self.coverage_anchor_time >= self.stall_seconds - 1e-8:
            self.termination = "no_route_progress"
        if not self.termination and self.time >= self.seconds - 1e-8:
            self.termination = "time_limit"
        return {"step": self.steps - 1, "sim_time_s": self.time, "pose_before": before,
                "pose": dict(self.pose), "command": command, "inference_ms": float(inference_ms),
                "cross_track_error_m": self.nearest()[0], "off_track": self.off,
                "progress_m": self.progress, "route_coverage_fraction": float(self.covered.mean()), "termination": self.termination}

    def summary(self):
        return {"termination": self.termination, "success": self.termination == "lap_complete" and not self.contacts,
                "passed_at_s": self.passed_at,
                "contacts": self.contacts, "stall_seconds": self.stall_seconds,
                "since_last_cm_s": self.time-self.anchor_time,
                **(self.policy.summary() if self.policy else {}),
                "laps_completed": int(self.termination == "lap_complete"),
                "collision": bool(self.contacts), "collision_pose": self.collision_pose, "simulated_seconds": self.time,
                "steps": self.steps, "distance_m": self.distance, "route_length_m": self.route_length,
                "net_progress_m": self.progress,
                "route_coverage_fraction": float(self.covered.mean()), "evaluation_version": self.evaluation_version,
                "route_traversal_sign": self.route_direction,
                "completion_fraction": max(0., min(float(self.covered.mean()), self.progress / self.route_length)),
                "mean_cross_track_error_m": self.error_integral / self.time if self.time else None,
                "max_cross_track_error_m": self.max_error, "off_track_seconds": self.off_time,
                "off_track_events": self.off_events, "started_off_track": self.started_off,
                "recovered": self.recovered if self.started_off else None,
                "stop_fraction": self.stops / self.steps if self.steps else None,
                "stop_and_action_reasons": dict(self.reasons),
                "inference_p50_ms": float(np.percentile(self.inference_ms, 50)) if self.inference_ms else None,
                "inference_p95_ms": float(np.percentile(self.inference_ms, 95)) if self.inference_ms else None}


class Recorder:
    def __init__(self, directory, episode, metadata, options):
        self.directory = Path(directory).resolve()
        self.directory.mkdir(parents=True, exist_ok=False)
        (self.directory / "frames").mkdir()
        self.episode = episode
        self.records = []
        self.started = time.perf_counter()
        self.closed = False
        sources = (list(ROOT.glob("*.py")) + list((ROOT.parent / "mobilenetv2_tools/jetank_ml").glob("*.py"))
                   + list((ROOT.parent / "baseline_training").glob("*.py")))
        assets = [ROOT / episode.config.get("appearance", {}).get(k, "") for k in ("mat_albedo", "mat_relief", "mat_semantic", "carpet_albedo")]
        assets.append(ROOT / episode.config["track"].get("path_file", ""))
        self.context = {"version": 1, "scope": "synthetic_closed_loop_only", "clock": "fixed_step_lockstep",
                        "model": metadata, "options": options, "config_hash": digest(episode.config),
                        "source_hash": digest({str(p.relative_to(ROOT.parent)): file_hash(p) for p in sorted(sources)}),
                        "asset_hashes": {str(p): file_hash(p) for p in assets if p.is_file()},
                        "limits": ["Virtual drivetrain and camera parameters are estimates.",
                                   "PC render/inference timing is not Jetson latency.",
                                   "New seeds share the same map; training overlap is not automatically proven absent."]}
        write_json(self.directory / "context.json", self.context)
        write_json(self.directory / "config.json", episode.config)
        write_json(self.directory / "scene.json", {"frame": episode.frame, "obstacles": episode.obstacles})
        write_json(self.directory / "summary.json", {"status": "running"})
        self.stream = (self.directory / "trajectory.jsonl").open("w", encoding="utf-8")

    def append(self, row, outputs, image):
        row = dict(row, outputs=[np.asarray(o).tolist() for o in outputs], image=image)
        self.records.append(row)
        self.stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        self.stream.flush()

    def finish(self, termination=None, error=None):
        if self.closed:
            return self.report
        self.closed = True
        if termination and not self.episode.termination:
            self.episode.termination = termination
        self.stream.close()
        status = "error" if error else ("complete" if self.episode.termination in ("lap_complete", "goal_reached", "safe_stop", "wrong_branch", "missed_gate", "collision", "stalled", "no_route_progress", "time_limit", "off_track", "line_lost", "recovery_failed") else "cancelled")
        self.report = dict(self.episode.summary(), **outcomes.diagnostics(self.records), status=status,
                           steering=self.context["model"].get("steering"),
                           placement=self.episode.frame.get("placement"),
                           seed=self.context["options"].get("seed"),
                           wall_seconds=time.perf_counter() - self.started,
                           scope="collision_course_synthetic" if self.episode.frame.get("course") else
                           "rejoin_collision_synthetic_study" if self.episode.policy else
                           "single_head_synthetic_study" if self.context["model"].get("single_head_study") else "synthetic_closed_loop_only", error=error,
                           single_head_study=self.context["model"].get("single_head_study"),
                           model_limitations=self.context["model"].get("limitations") or [])
        write_json(self.directory / "summary.json", self.report)
        self.write_html()
        return self.report

    def map_html(self):
        frame = self.episode.frame
        if frame.get("course"):
            from course_view import map_svg, stage_card
            graphic = map_svg(frame["course"],frame["objects"],self.records,stages=self.report["stages"])
            return graphic + stage_card(self.report,frame["objects"])
        pts = self.episode.points
        trajectory = [self.episode.frame["pose"]] + [r["pose"] for r in self.records]
        xs = [p[0] for p in pts] + [p["x"] for p in trajectory]
        ys = [p[1] for p in pts] + [p["y"] for p in trajectory]
        lo_x, lo_y = min(xs) - .1, min(ys) - .1
        scale = 460 / max(max(xs) - lo_x + .1, max(ys) - lo_y + .1)
        xy = lambda x, y: "%g,%g" % (20 + (x - lo_x) * scale, 500 - (y - lo_y) * scale)
        route = " ".join(xy(*p[:2]) for p in pts + pts[:1])
        path = " ".join(xy(p["x"], p["y"]) for p in trajectory)
        markers = ""
        trial = self.episode.frame.get("placement")
        if trial:
            obj = self.episode.frame["objects"][0]
            color = "#ca4927" if trial["mode"] == "block" else "#266bbc"
            if obj["shape"] in ("cylinder", "sphere"):
                cx, cy = xy(obj["x"], obj["y"]).split(",")
                markers = f'<circle cx="{cx}" cy="{cy}" r="{obj["radius"]*scale}" fill="{color}"/>'
            else:
                from geometry import corners
                rect = corners(obj["x"], obj["y"], obj["yaw"], obj["length"], obj["width"])
                markers = '<polygon fill="%s" points="%s"/>' % (color, " ".join(xy(*p) for p in rect))
        caption = ""
        if trial:
            label = "경로 차단" if trial["mode"] == "block" else "길옆 통과"
            caption = f'<p>{label} · 경로를 따라 {trial["along_m"]*100:.1f}cm 앞 · 첫 화면에서 장애물 {trial["visible_pixels"]}픽셀</p>'
        return '<svg width="520" height="520" viewBox="0 0 520 520"><polyline fill="none" stroke="#a2aab3" stroke-width="4" points="' + route + '"/><polyline fill="none" stroke="#008e83" stroke-width="3" points="' + path + '"/>' + markers + '</svg>' + caption

    def write_html(self):
        images = "".join('<a href="%s"><img loading="lazy" width="160" src="%s" title="%s"></a>' %
                         (html.escape(r["image"]), html.escape(r["image"]), html.escape("%s: %s" % (r["step"], r["command"]["reason"])))
                         for r in self.records if r.get("image"))
        document = '<!doctype html><meta charset="utf-8"><title>JETANK simulation evaluation</title><style>body{font:16px system-ui;margin:32px;max-width:1100px;background:#f5f7fa;color:#182431}pre{white-space:pre-wrap}img{margin:4px}svg{background:white;border:1px solid #ccd4dd}</style><h1>JETANK 가상 주행 평가</h1><p>가상환경 결과 · 회색: 도로 / 청록: 실제 이동 경로. 실차 성능과 별개입니다.</p>' + self.map_html() + '<pre>' + html.escape(json.dumps(self.report, ensure_ascii=False, indent=2)) + '</pre><h2>모델이 본 이미지</h2>' + images
        document = document.replace("<pre>", outcomes.explain(self.report) + outcomes.guide() + "<pre>", 1)
        (self.directory / "index.html").write_text(document, encoding="utf-8")
