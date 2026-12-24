# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender batch closed-loop evaluation. Run through launch.py evaluate."""
import argparse
import copy
from datetime import datetime
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import bpy
import outcomes
import course
from cycles_runtime import CHOICES, runtime
import numpy as np

from camera_effects import jpeg_preview
from collect import prepare_sample
from geometry import load_config, sample_layout, SCENARIOS
from model_bridge import ModelBridge
from renderer import actual_pose_and_obstacles, camera_model, render_sensor_rgb, write_png
from sim_core import Episode, Recorder, choose_sim, validate_config
from jetank_ml.common import pixel_waypoints, write_json


def select_start(config, layout, scenario, seed, spec, visible_start):
    from road_failure_data import observe

    # The observation gate chooses only the initial pose. No ground truth is
    # forwarded to inference or used to choose motion during the episode.
    for offset in range(64 if visible_start else 1):
        frame = prepare_sample(config, layout, scenario, (seed + 8191 * offset) % 2147483647)
        if not visible_start:
            return frame, {}
        _, valid, _, pixels = observe(bpy.context.scene, frame, config, spec)
        if any(valid):
            return frame, {"start_visible_waypoints": int(sum(valid)), "start_track_pixels": pixels,
                           "start_observation_attempts": offset + 1}
    raise RuntimeError(f"No start with a visible route waypoint for {scenario} (seed {seed})")


def apply_pose(scene, pose):
    rig = scene.objects["Jetank_Rig"]
    rig.location.x, rig.location.y = pose["x"], pose["y"]
    rig.rotation_euler.z = pose["yaw"]
    bpy.context.view_layer.update()


def aggregate(reports):
    n = len(reports)
    recovery = [r for r in reports if r["started_off_track"]]
    return {"episodes": n, "success_rate": sum(r["success"] for r in reports) / n if n else None,
            "collision_rate": sum(r["collision"] for r in reports) / n if n else None,
            "stalled_episodes": sum(r["termination"] == "stalled" for r in reports),
            "no_route_progress_episodes": sum(r["termination"] == "no_route_progress" for r in reports),
            "recovery_rate": sum(bool(r["recovered"]) for r in recovery) / len(recovery) if recovery else None,
            "mean_completion_fraction": float(np.mean([r["completion_fraction"] for r in reports])) if n else None,
            "total_distance_m": sum(r["distance_m"] for r in reports),
            "simulated_seconds": sum(r["simulated_seconds"] for r in reports)}


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render-backend", choices=CHOICES)
    placement = parser.add_mutually_exclusive_group()
    placement.add_argument("--no-random-obstacles", action="store_true")
    placement.add_argument("--test-obstacle", choices=("block","side"))
    placement.add_argument("--course", choices=course.MODES)
    parser.add_argument("--probe-set", action="store_true")
    parser.add_argument("--gap-cm", type=int, choices=course.GAPS, default=30)
    parser.add_argument("--first-open", type=int, choices=(-1,0,1), default=0)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--inference-python")
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--episodes", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261114)
    parser.add_argument("--seconds", type=float, default=60.)
    parser.add_argument("--dt", type=float, default=.1)
    parser.add_argument("--speed", type=float)
    parser.add_argument("--stall-seconds", type=float, default=8.)
    parser.add_argument("--scenarios", nargs="+", choices=SCENARIOS)
    parser.add_argument("--renderer", choices=["cycles", "eevee"], default="cycles")
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--eevee-samples", type=int, default=64)
    parser.add_argument("--visible-start", action="store_true", help="Require actual visibility of at least one route waypoint at start")
    steering = parser.add_mutually_exclusive_group()
    steering.add_argument("--rejoin", action="store_true")
    parser.add_argument("--avoidance", choices=("stop","avoid","recover","road_only"), default="stop")
    steering.add_argument("--line-assist", action="store_true", help="Follow visible tape in a collision-only study")
    steering.add_argument("--center-tracking", action="store_true", help="Aim the body at predicted waypoints using the virtual ground plane")
    steering.add_argument("--path-tracking", action="store_true", help="Follow the camera-visible dark centerline using recent virtual ego motion")
    args = parser.parse_args(argv)
    if args.scenarios is None:
        args.scenarios = ["on_track"] if args.course else list(SCENARIOS)
    if args.speed is None:
        args.speed = .08 if args.course else .12
    if not 1 <= args.episodes <= 10000 or not 1 <= args.samples <= 1024 or not 1 <= args.eevee_samples <= 1024 or not 0 <= args.seed < 2147483647 - args.episodes:
        parser.error("Invalid episode count, samples or seed")
    if not 0 < args.speed <= .25 or not 0 < args.dt <= .25 or not 0 < args.seconds <= 86400 or not 0 < args.stall_seconds <= 86400:
        parser.error("Invalid speed, time step or episode duration")
    if args.probe_set and not args.course:
        parser.error("Matched comparisons require --course")
    if args.course and (args.rejoin or args.center_tracking or args.line_assist or args.path_tracking
                        or args.visible_start or args.scenarios != ["on_track"] or args.dt != .1 or args.speed != .08):
        parser.error("Course uses --scenarios on_track, 10 Hz and its own camera steering at 0.08 m/s")
    if args.avoidance != "stop" and not args.rejoin:
        parser.error("Bypass needs the rejoin study")
    if args.avoidance == "road_only" and (not args.no_random_obstacles
            or not set(args.scenarios) <= {"on_track", "reverse"}):
        parser.error("Road-only comparison needs an empty on-track or reverse trial")
    if args.rejoin and args.dt != .1:
        parser.error("Rejoin study expects 10 Hz")
    output = (args.output or ROOT / "evaluations" / datetime.now().strftime("batch_%Y%m%d_%H%M%S_%f")).resolve()
    output.mkdir(parents=True, exist_ok=False)
    options = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    options["output"] = str(output)
    options["blender_version"] = bpy.app.version_string
    write_json(output / "options.json", options)
    write_json(output / "summary.json", {"status": "running", "planned_episodes": args.episodes})
    bridge, recorder = None, None
    reports = []
    started = time.perf_counter()
    try:
        bridge = ModelBridge(args.model, args.inference_python, road_dt=args.dt if args.rejoin else None)
        ready = bridge.wait()
        spec = ready["contract"]
        if args.course:
            if ready["metadata"].get("single_head_study") != "collision" or "motion" not in spec:
                raise ValueError("Course requires a collision-only v6 motion study")
            ready["metadata"].update(steering="camera_forks_v1", limitations=[
                "Synthetic branching-course tape steering with collision-head gates. No learned road head.",
                "Course success measures combined steering and collision prediction."])
        if args.line_assist:
            from line_assist import observe
            if ready["metadata"].get("single_head_study") != "collision" or not pixel_waypoints(spec) or "motion" not in spec:
                raise ValueError("Line assist requires the collision-only motion study")
            ready["metadata"].update(steering="rgb_tape", limitations=[
                "Collision-only ONNX. Simulation replaces the fixed target with RGB tape observations.",
                "No learned road head or branch identification. Synthetic evaluation only."])
        if args.visible_start and not pixel_waypoints(spec):
            raise ValueError("Visible-start evaluation requires a fixed pixel-row contract")
        if (args.center_tracking or args.path_tracking) and (not pixel_waypoints(spec) or "motion" not in spec):
            raise ValueError("Center tracking requires the motion-conditioned pixel contract")
        config = copy.deepcopy(load_config(args.config))
        if args.render_backend and args.renderer == "cycles":
            runtime.configure(args.render_backend)
        if args.no_random_obstacles:
            config["randomization"]["obstacle_count"] = [0, 0]
        config["track"]["routes"] = [spec["route_id"]]
        config["render"].update(engine="CYCLES", samples=args.samples)
        if args.renderer == "eevee":
            engines = {item.identifier for item in bpy.context.scene.render.bl_rna.properties["engine"].enum_items}
            config["render"]["engine"] = "BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in engines else "BLENDER_EEVEE"
            bpy.context.scene.eevee.taa_render_samples = args.eevee_samples
        validate_config(config, spec, spec["route_id"])
        write_json(output / "model.json", ready)
        probes = None
        if args.probe_set:
            from course_probes import run
            probes = run(output, config, sample_layout(config,args.seed), args.seed, args.gap_cm, spec, bridge)
        for index in range(args.episodes):
            if args.rejoin and index:
                # Fresh perception and MatDrive history at every start.
                bridge.close()
                bridge = ModelBridge(args.model, args.inference_python, road_dt=args.dt)
                if bridge.wait()["metadata"] != ready["metadata"]:
                    raise RuntimeError("Runtime changed between episodes")
            scenario = args.scenarios[index % len(args.scenarios)]
            seed = args.seed + index
            layout = sample_layout(config, seed)
            initial_rgb = None
            follower = None
            if args.course:
                from renderer import build_scene
                from course_episode import CourseEpisode
                from course_control import ForkFollower
                frame = course.make_frame(layout, args.course, seed, args.gap_cm, args.first_open)
                start_observation = {}
                build_scene(frame, config)
                follower = ForkFollower(spec, config["drive"], camera_model(config,frame), config["camera"])
            elif args.test_obstacle:
                from drive_obstacles import prepare_trial
                if args.visible_start or not pixel_waypoints(spec) or "motion" not in spec:
                    raise ValueError("Route tests require pixel motion and their own visibility gate")
                frame, start_observation, initial_rgb = prepare_trial(
                    config, layout, scenario, seed+100000, spec, args.test_obstacle,
                    args.seconds, args.speed, output)
                print("SIM_PLACEMENT " + json.dumps(frame["placement"]), flush=True)
            else:
                frame, start_observation = select_start(config, layout, scenario,
                                                        seed+100000, spec, args.visible_start)
            scene = bpy.context.scene
            pose, obstacles = actual_pose_and_obstacles(scene)
            # Scene colliders also include fixed walls and furniture. They
            # remain active in physics even when no test objects are present.
            if args.avoidance == "road_only" and frame["objects"]:
                raise ValueError("Road-only comparison requires an empty scene")
            frame["pose"] = pose
            center_camera = None
            visual_path = None
            if args.center_tracking or args.path_tracking:
                from collect_road import camera_transform
                center_camera = camera_model(config, frame)
                center_camera["body_from_camera_opencv"] = camera_transform(
                    {"x": 0., "y": 0., "yaw": 0.}, frame["layout"]["camera"])
                if args.path_tracking:
                    from path_tracking import PathTracker
                    visual_path = PathTracker(center_camera)
            if args.course:
                episode = CourseEpisode(frame, config, obstacles, args.seconds, args.dt, args.stall_seconds, spec)
            else:
                episode = Episode(frame, config, obstacles, args.seconds, args.dt, args.stall_seconds, bidirectional=pixel_waypoints(spec), motion_spec=spec)
            recorder = Recorder(output / ("episode_%03d_%s" % (index, scenario)), episode, ready["metadata"], dict(options, episode_index=index, seed=seed, scenario=scenario, **start_observation))
            controller = None
            if args.rejoin:
                from bypass import RoadPolicy
                controller = RoadPolicy(spec, config["drive"], args.speed, args.avoidance,
                                        camera_model(config,frame), config["camera"])
                episode.policy = controller
            missing = 0
            while not episode.termination:
                if initial_rgb is not None:
                    rgb, initial_rgb = initial_rgb, None
                else:
                    _, rgb, _ = render_sensor_rgb(scene, frame, config, scratch=str(recorder.directory))
                    rgb, _ = jpeg_preview(rgb, config["jpeg"], recorder.directory)
                image = "frames/%06d.png" % episode.steps
                twist = episode.inference_state(spec)
                bridge.submit(rgb, twist)
                write_png(recorder.directory / image, rgb)
                prediction = bridge.wait()
                outputs = [np.asarray(v) for v in prediction["outputs"]]
                if args.line_assist:
                    outputs = observe(rgb, spec["waypoint_rows_px"], outputs[0])
                    missing = missing + 1 if outputs[3][0, 0] < 0 else 0
                if follower:
                    command = follower.choose(rgb, outputs[0], prediction["motions"])
                elif controller:
                    command = controller.choose(outputs[0], prediction["motions"], prediction["road"], twist)
                else:
                    command = choose_sim(outputs, spec, config["drive"], args.speed, prediction.get("motions"), episode.motion_supervisor,
                                         center_camera=center_camera, visual_path=visual_path, rgb=rgb, line_assist=args.line_assist)
                before = episode.time
                row = episode.advance(command, prediction["inference_ms"])
                if follower and follower.missing >= 3 and not episode.termination:
                    row["termination"] = episode.termination = "line_lost"
                if visual_path is not None:
                    visual_path.advance(twist, episode.inference_state(spec), episode.time - before)
                if controller:
                    controller.advance(twist, episode.inference_state(spec), episode.time-before)
                    row["road"] = prediction["road"]
                    row["phase"] = controller.phase
                    if episode.termination == "collision":
                        row["contact"] = True
                        if episode.time < args.seconds and controller.contact():
                            episode.termination = None
                    if not episode.termination:
                        if controller.failed:
                            episode.termination = "recovery_failed"
                        elif controller.lost:
                            episode.termination = "line_lost"
                        elif episode.off and (not episode.started_off or episode.recovered) and (
                                not controller.maneuver or row["cross_track_error_m"] > .18):
                            episode.termination = "off_track"
                    row["termination"] = episode.termination
                # Evaluation boundary only. No route geometry enters command selection.
                if args.line_assist and not episode.termination:
                    if episode.off_events > int(episode.started_off):
                        episode.termination = "off_track"
                    elif missing >= 3:
                        episode.termination = "line_lost"
                    row["termination"] = episode.termination
                recorder.append(row, outputs, image)
                apply_pose(scene, episode.pose)
                print("SIM_STEP " + json.dumps({"episode": index, "step": episode.steps, "action": command["action"], "reason": command["reason"], "phase": row.get("phase"), "sim_time": episode.time}), flush=True)
            report = dict(recorder.finish(), scenario=scenario, seed=seed, directory=recorder.directory.name,
                          **start_observation)
            reports.append(report)
            recorder = None
            write_json(output / "summary.json", {"status": "running", "planned_episodes": args.episodes, "results": reports})
        summary = dict(aggregate(reports), status="complete", scope="collision_course_synthetic" if args.course else "synthetic_closed_loop_only",
                       wall_seconds=time.perf_counter() - started, results=reports,
                       model=ready["metadata"], renderer=args.renderer, cycles=runtime.info,
                       by_scenario={s: aggregate([r for r in reports if r["scenario"] == s]) for s in args.scenarios})
        if probes:
            summary["probes"] = probes
        write_json(output / "summary.json", summary)
        import html
        links = "".join('<li><a href="%s/index.html">%s · %s</a></li>' % (r["directory"], r["scenario"], r["termination"]) for r in reports)
        diagnostics = ""
        if probes:
            from course_view import probe_card
            diagnostics = probe_card(probes, lambda i: f"probes/{i:02d}.png")
        (output / "index.html").write_text('<!doctype html><meta charset="utf-8"><title>JETANK evaluation</title><h1>JETANK 가상 주행 평가</h1><ul>' + links + '</ul>' + diagnostics + outcomes.guide() + '<pre>' + html.escape(json.dumps(summary, ensure_ascii=False, indent=2)) + '</pre>', encoding="utf-8")
        print("SIM_EVALUATION " + str(output), flush=True)
        return 0
    except BaseException as exc:
        if recorder:
            reports.append(recorder.finish("error", str(exc)))
        write_json(output / "summary.json", {"status": "error", "error": str(exc), "results": reports})
        raise
    finally:
        if bridge:
            bridge.close()


if __name__ == "__main__":
    main()
