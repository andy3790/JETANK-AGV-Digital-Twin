"""Identical RGB trials on the photographed mat and scoring of independent overhead-video field tests."""
import argparse
import math
from pathlib import Path
import sys
import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw
from field_recordings import development_run_id, ROOT, load, save, sha, records, timed_commands
from field_phone import phone_poses
sys.path.insert(0, str(ROOT / "virtual_track"))
sys.path.insert(0, str(ROOT / "team_tools/jetson_upload"))
from field_twin import MatCamera, approved, initial_profile
from field_timing import CommandTiming
from drive_model import integrate
from yellow_scenarios import PathArc, scenario, Checkpoints, arc_for_direction
from auto_track import AutoTrack


class TrajectoryScore:
    def __init__(self, layout, sign):
        self.route = PathArc(layout["outer_points"], True)
        self.branch = PathArc(layout["branches"][-1], False)
        self.sign = sign
        self.cells = np.zeros(512, bool)
        self.bins = [[] for _ in range(128)]
        self.previous = None
        self.total = self.travel = 0.
        self.wrong = 0
        self.on_branch = False

    def append(self, sample):
        _, x, y, _ = sample
        xy = np.array([x, y])
        pos, err = self.route.nearest(xy)
        berr = self.branch.nearest(xy)[1]
        inside = err > .032 and berr + .014 < err
        if inside and not self.on_branch:
            self.wrong += 1
        self.on_branch = inside
        prev = self.previous
        length = self.route.length
        if prev is not None:
            ds = float(np.linalg.norm(xy - prev[0]))
            self.travel += ds
            delta = ((pos - prev[1] + length / 2) % length - length / 2) * self.sign
            if ds > 1e-6:
                self.bins[int(pos / length * 128) % 128].append([err, ds])
            if max(err, prev[2]) <= .10 and abs(delta) <= 3 * ds + .001:
                self.total += delta
                if delta > 0:
                    for at in np.linspace(prev[1], prev[1] + self.sign * delta, max(2, math.ceil(delta / length * 512) + 1)):
                        self.cells[int((at % length) / length * 512) % 512] = True
        self.previous = (xy, pos, err)

    @property
    def lap(self):
        return bool(self.total >= self.route.length and self.cells.mean() >= .99)

    def result(self):
        return dict(net_laps=self.total/self.route.length, coverage=float(self.cells.mean()), distance_m=self.travel,
                    wrong_branch_entries=self.wrong, lap=self.lap, bins=self.bins)


def trajectory(layout, samples, sign):
    scorer = TrajectoryScore(layout, sign)
    for sample in samples:
        scorer.append(sample)
    return scorer.result()


def common_error(a, b):
    common = [i for i, (left, right) in enumerate(zip(a, b)) if left and right]

    def measure(groups):
        errors = []
        weights = []
        for i in common:
            e, d = np.asarray(groups[i]).T
            errors.extend(e)
            weights.extend(d / d.sum())
        if not errors:
            return None
        idx = np.argsort(errors)
        e = np.array(errors)[idx]
        w = np.array(weights)[idx]
        w /= w.sum()
        return dict(mean_mm=float(1000 * np.sum(e * w)), p95_mm=float(1000 * e[np.searchsorted(np.cumsum(w), .95)]))
    return dict(shared_bins=len(common), baseline=measure(a), candidate=measure(b))


def plot(layout, runs, file):
    width = 440
    side = layout["map_side_m"] * 1.1
    keys = sorted({r["trial"] for r in runs})
    canvas = Image.new("RGB", (width * min(len(keys), 3), (width + 20) * math.ceil(len(keys) / 3)), "#fffefa")
    d = ImageDraw.Draw(canvas)
    for i, key in enumerate(keys):
        ox = (i % 3) * width
        oy = (i // 3) * (width + 20)

        def coords(line):
            return [(ox + width * (.5 + x / side), oy + 24 + width * (.5 - y / side)) for x, y in line]
        outer = layout["outer_points"]
        d.line(coords(outer + [outer[0]]), fill="#929b95", width=6)
        for branch in layout["branches"]:
            d.line(coords(branch), fill="#b6aaa3", width=2)
        for row in [r for r in runs if r["trial"] == key]:
            color = "#007d81" if row["version"] == "auto" else "#c05b29"
            path = coords([(v[1], v[2]) for v in row["samples"]])
            if len(path) > 1:
                d.line(path, fill=color, width=2)
            x, y = path[0]
            d.ellipse((x - 4, y - 4, x + 4, y + 4), fill=color)
        d.text((ox + 10, oy + 3), key + "   teal: auto   orange: previous", fill="#263833")
    canvas.save(file)


class Inference:
    def __init__(self, path):
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = opt.inter_op_num_threads = 1
        self.s = ort.InferenceSession(str(path), opt, providers=["CPUExecutionProvider"])

    def __call__(self, rgb):
        x = (rgb.astype(np.float32) / 255. - np.float32([.485, .456, .406])) / np.float32([.229, .224, .225])
        return self.s.run(None, {"image": np.ascontiguousarray(x.transpose(2, 0, 1)[None])})


def previous_runner(upload, net, sign):
    sys.path.insert(0, str(upload))
    from junction_policy import make_junction, junction_step
    ctl = make_junction(upload, "forward" if sign > 0 else "reverse")

    def step(rgb, t, delay):
        values = dict(zip([v.name for v in net.s.get_outputs()], net(rgb)))
        sigmoid = lambda v: 1 / (1 + np.exp(-np.clip(v, -50, 50)))
        return junction_step(ctl, rgb[:, :, ::-1], values["waypoints_px"][0], sigmoid(values["waypoint_visible_logits"][0]),
                             float(sigmoid(values["road_visible_logit"][0, 0])), .39, t + delay, t)[0]
    return step


def trial(twin, profile, step, pose, sign, seed, kind, target=()):
    layout = twin.layout
    scorer = TrajectoryScore(layout, sign)
    clock = CommandTiming()
    samples = []
    vel = (0., 0.)
    points = Checkpoints(list(target))
    t = 0.
    stops = 0
    moving = False
    last_motion = 0.
    anchor = np.array([pose["x"], pose["y"]])
    first = None
    last_check = 0.
    timings = profile["timing_pairs"]
    i = 0
    while t < 125:
        coords = tuple(pose[k] for k in ("x", "y", "yaw"))
        rgb, mask = twin.render(coords, yaw_rate=(vel[1] - vel[0]) / profile["drive"]["effective_track_separation_m"])
        if first is None:
            import hashlib
            first = hashlib.sha256(rgb.tobytes()).hexdigest()
        dt, latency = timings[(seed + i) % len(timings)]
        dt = float(np.clip(dt, .006, 1.))
        pair = step(rgb, t, float(latency)) or (0., 0.)
        seen = bool(np.count_nonzero(mask == 1) > 120)
        if moving and not any(pair) and seen:
            stops += 1
        moving = any(pair)
        samples.append([t, *coords])
        scorer.append(samples[-1])
        clock.submit(t, latency, pair)
        for duration, applied in clock.advance(t + dt):
            pose, vel = integrate(pose, vel, *applied, duration, profile["drive"])
        t += dt
        i += 1
        xy = np.array([pose["x"], pose["y"]])
        if np.linalg.norm(xy - anchor) > .012:
            last_motion = t
            anchor = xy
        if t - last_motion > 8.:
            break
        if target and points.update(pose, t):
            break
        if not target and t - last_check > 2.:
            last_check = t
            if scorer.lap:
                break
    scores = scorer.result()
    return dict(samples=samples, first_rgb=first, visible_stops=stops, **scores,
                merge_pass=bool(target and len(points.times) == len(target)))


def summarize(layout, runs, out):
    out.mkdir(parents=True, exist_ok=True)
    pairs = {}
    for trial_id in {r["trial"] for r in runs}:
        selected = [r for r in runs if r["trial"] == trial_id]
        by_version = {r["version"]: r for r in selected}
        if len(selected) != len(by_version):
            raise ValueError("Duplicate trial and version: " + trial_id)
        if len(by_version) == 2:
            a, b = by_version["previous"], by_version["auto"]
            if a.get("first_rgb") != b.get("first_rgb"):
                raise ValueError("Unmatched simulation starts")
            pairs[trial_id] = common_error(a["bins"], b["bins"])
            if "start_pose" in a:
                pa, pb = np.asarray(a["start_pose"]), np.asarray(b["start_pose"])
                yaw = abs((pa[2] - pb[2] + np.pi) % (2 * np.pi) - np.pi)
                pairs[trial_id].update(start_distance_m=float(np.linalg.norm(pa[:2] - pb[:2])),
                                       start_heading_deg=float(np.rad2deg(yaw)))
    for r in runs:
        r.pop("bins")
    comparisons = dict(runs=runs, common_center_error=pairs)
    save(out / "trials.json", comparisons)
    plot(layout, runs, out / "trajectories.png")
    return comparisons


def simulated(profile_path, candidate, old_upload, old_onnx, out):
    profile = load(profile_path)
    if not approved(profile):
        raise ValueError("Measured, held-out-verified simulation required")
    spec = load(candidate / "auto_candidate.json")
    if sha(profile_path) != spec["sha256"]["field_profile.json"] or sha(candidate / "auto_track.onnx") != spec["sha256"]["auto_track.onnx"]:
        raise ValueError("Candidate/profile mismatch")
    profile["track_probability"] = spec["track_probability"]
    twin = MatCamera(profile)
    road = PathArc(twin.layout["outer_points"], True)
    trained = Inference(candidate / "auto_track.onnx")
    legacy = Inference(old_onnx)
    runs = []
    for k, fraction in enumerate((.05, .40, .74)):
        for j in range(100):
            at = (fraction + j / 100) * road.length
            xy = road.at(at)
            d = road.tangent(at)
            shared_starts = {s: dict(x=xy[0], y=xy[1], yaw=np.arctan2(s * d[1], s * d[0])) for s in (1, -1)}
            if all(np.count_nonzero(twin.render(tuple(v.values()))[1] == 1) > 24 for v in shared_starts.values()):
                break
        else:
            raise ValueError("No common visible position for both headings")
        for sign in (1, -1):
            for kind in ("lap", "merge"):
                if kind == "lap":
                    pose = shared_starts[sign]
                    target = []
                else:
                    pose, target = scenario(dict(reference_map=twin.layout), "merge", sign < 0, k, "audit")
                    # Continue through the next outer corner (at least 50 degrees of tangent change).
                    end, _ = road.nearest(target[-1][0])
                    tan = road.tangent(end)
                    for delta in np.arange(.03, road.length / 2, .01):
                        at = end + sign * delta
                        if road.tangent(at) @ tan < .64:
                            target.append((road.at(at + .06 * sign), road.tangent(at + .06 * sign) * sign, .045))
                            break
                for version in ("previous", "auto"):
                    if version == "previous":
                        step = previous_runner(old_upload, legacy, sign)
                    else:
                        ctl = AutoTrack(profile)

                        def step(rgb, t, delay):
                            logits = trained(rgb)[0][0]
                            p = np.exp(logits - np.max(logits, axis=0))
                            ctl.frame_mask = p / p.sum(axis=0)
                            return ctl.step(rgb[:, :, ::-1], .39, t + delay, t)[0]
                    r = trial(twin, profile, step, pose.copy(), sign, 97 * k + 33, kind, target)
                    runs.append(dict(r, trial="%s_%d_%s" % (kind, k, "fwd" if sign > 0 else "rev"), version=version))
    report = summarize(twin.layout, runs, out)
    laps = [r for r in runs if r["version"] == "auto" and r["trial"].startswith("lap_")]
    merges = [r for r in runs if r["version"] == "auto" and r["trial"].startswith("merge_")]
    save(out / "sim_acceptance.json", dict(model_sha256=spec["sha256"]["auto_track.onnx"], pwm=.39,
         registered_laps=len(laps), passed_laps=sum(r["lap"] for r in laps),
         all_laps=len(laps) == 6 and all(r["lap"] and not r["wrong_branch_entries"] and not r["visible_stops"] for r in laps),
         all_merges=bool(merges) and all(r["merge_pass"] for r in merges)))
    return report


def recovery_targets(layout, sign):
    outer = PathArc(layout["outer_points"], True)
    branch = PathArc(layout["branches"][-1], False)
    _, end, _ = arc_for_direction(outer, branch, sign)
    distances = [.045, .105, .175]
    before = outer.tangent(end + sign * distances[-1])
    for delta in np.arange(.20, .7 * outer.length, .01):
        if outer.tangent(end + sign * delta) @ before < .64:
            distances.append(delta + .06)
            break
    return Checkpoints([(outer.at(end + sign * d), sign * outer.tangent(end + sign * d), .045) for d in distances])


def stopping_distance(times, poses, command_s, until_s):
    idx = np.flatnonzero((times >= command_s) & (times < until_s))
    if not len(idx):
        return None
    origin = poses[idx[0], :2]
    for i in idx:
        end = int(np.searchsorted(times, times[i] + .20))
        if end >= len(times) or times[end] >= until_s:
            break
        if np.max(np.linalg.norm(poses[i:end + 1, :2] - poses[i, :2], axis=1)) <= .003:
            return float(np.linalg.norm(poses[i, :2] - origin))
    return None


def straight_output_seconds(rec, frames, times, poses, layout, expected_pwm):
    """Longest observed straight interval at the selected outer-track output."""
    route=PathArc(layout["outer_points"],True)
    straight=set()
    for n,frame in frames.items():
        t=frame["capture_mono_s"]
        if t<times[0] or t>times[-1]:
            continue
        xy=[np.interp(t,times,poses[:,i]) for i in (0,1)]
        s,err=route.nearest(xy)
        if err<=.055 and np.dot(route.tangent(s-.035),route.tangent(s+.035))>=.985:
            straight.add(n)
    start=last_deadline=None
    longest=0.
    for event in rec:
        if event.get("kind")!="motor":
            continue
        stamp=event["mono_s"]
        good=(event.get("reason")=="fresh_command" and event.get("frame") in straight
              and all(abs(event[key]-expected_pwm)<=.020001 for key in ("left_pwm","right_pwm")))
        if not good:
            start=last_deadline=None
            continue
        if start is None or last_deadline is None or stamp>last_deadline:
            start=stamp
        last_deadline=event["deadline_mono_s"]
        longest=max(longest,stamp-start)
    return float(longest)


def physical(manifest, candidate, sim_report, out):
    meta = load(manifest)
    layout = MatCamera(dict(initial_profile(), mat_side_m=meta["mat_side_m"])).layout
    root = manifest.parent
    runs = []
    uids = set()
    modern=(candidate/"drive.json").is_file()
    sim=load(sim_report)
    expected_pwm=float(meta.get("pwm",.40 if modern else .39))
    timing_logs=set()
    if modern:
        spec=load(candidate/"drive.json")
        model_sha=sha(candidate/"road.onnx")
        if (model_sha!=spec["model_sha256"] or sim["model_sha256"]!=model_sha
                or spec["controller_sha256"]!=sim["controller_sha256"] or abs(sim["pwm"]-expected_pwm)>.0001):
            raise ValueError("Physical and simulated artifacts or speed differ")
        for name,h in spec["files"].items():
            if sha(candidate/name)!=h:
                raise ValueError("Modified field artifact: "+name)
        used = set(sim.get("development_run_ids", [])) | {
            development_run_id("03_track_follow_auto", .39),
            development_run_id("02_edge_corner_smooth", .75),
        }
    else:
        spec=load(candidate/"auto_candidate.json")
        profile=load(candidate/"field_profile.json")
        model_sha=spec["sha256"]["auto_track.onnx"]
        if (sim["model_sha256"]!=model_sha or sha(candidate/"auto_track.onnx")!=model_sha or
                sha(candidate/"field_profile.json")!=spec["sha256"]["field_profile.json"]):
            raise ValueError("Physical and simulated candidates differ")
        evidence=profile["evidence"]
        if isinstance(evidence,dict):
            timing_logs.update(evidence["timing_logs"])
            used={sim.get("historical_incident",{}).get("run_id")}
            if sim.get("controller_sha256")!=spec.get("controller_sha256"):
                raise ValueError("Physical and simulated controller versions differ")
        else:
            used={r["run_id"] for r in evidence}
        used.update(s[5:] for split in spec["sessions"].values() for s in split if s.startswith("real_"))
    if not meta["runs"]:
        raise ValueError("No recorded runs for physical evaluation")
    for run in meta["runs"]:
        rec = records(root / run["log"])
        uid = rec[0]["run_id"]
        timed_commands(rec, strict=True)
        if uid in uids or uid in used or (timing_logs and sha(root / run["log"]) in timing_logs):
            raise ValueError("Final physical test requires a fresh independent run")
        uids.add(uid)
        frames = {r["frame"]: r for r in rec if r["kind"] == "frame"}
        times, poses = phone_poses(run, meta, root, frames)
        trial_id, sign, version = run["trial"], run["scoring_sign"], run["version"]
        if sign not in (-1, 1) or version not in ("previous", "auto"):
            raise ValueError("Invalid scoring labels")
        if version == "auto" and ((not modern and rec[0].get("controller") != "auto") or rec[0].get("model_onnx_sha256") != model_sha):
            raise ValueError("Wrong recorded candidate")
        if modern and version=="auto" and rec[0].get("controller_sha256")!=spec["controller_sha256"]:
            raise ValueError("Wrong recorded steering")
        if modern and version=="previous":
            expected=meta["previous_artifact"]
            files={v["name"]:v.get("sha256") for v in rec[0].get("files",[]) if "name" in v}
            identity=rec[0].get("controller_sha256") or files.get("auto_candidate.json")
            if rec[0].get("model_onnx_sha256")!=expected["model_sha256"] or identity!=expected["controller_sha256"]:
                raise ValueError("Wrong recorded baseline hashes")
        if not modern and version == "previous" and rec[0].get("controller") == "auto":
            raise ValueError("Wrong recorded baseline")
        samples = np.column_stack((times - times[0], poses)).tolist()
        r = trajectory(layout, samples, sign)
        first, last = run["sync"][0][1], run["sync"][1][1]
        span = [fr for n, fr in sorted(frames.items()) if first <= n <= last]
        if not span or any(abs(f["slider_pwm"] - expected_pwm) > .0001 for f in span):
            raise ValueError("Unexpected trial speed")
        labels = {n for n, _, _, _ in run.get("outer_ink", [])}
        absent = set(run.get("no_track", []))
        reviewed_visible = labels | set(run.get("visible_frames", []))
        moves = [bool(q.get("command_pwm") and any(q["command_pwm"])) for q in span]
        stop_ids = [q["frame"] for j, q in enumerate(span) if j and moves[j - 1] and not moves[j]]
        false_go = sum(bool(frames[n].get("command_pwm") and any(frames[n]["command_pwm"])) for n in absent)
        errors = []
        missed = 0
        for n, y, lo, hi in run.get("outer_ink", []):
            if lo == 0 or hi == 223:
                continue
            path = (frames[n].get("track_observation") or {}).get("path", [])
            if version == "previous" and not path and frames[n].get("road_pass", False):
                path = [p for p, seen in zip(frames[n]["points_px"], frames[n]["point_pass"]) if seen]
            ordered = sorted(path, key=lambda p: p[1])
            if ordered and ordered[0][1] <= y <= ordered[-1][1]:
                x = np.interp(y, [p[1] for p in ordered], [p[0] for p in ordered])
                errors.append(abs(x - (lo + hi) / 2))
            else:
                missed += 1
        interventions = any(q.get("event") == "intervention" and first <= q.get("frame", -1) <= last for q in rec if q.get("frame") is not None)
        interventions = interventions or bool(run.get("intervened", False))
        kind = run["trial_kind"]
        accepted_negative = bool(kind == "negative" and absent and not any(moves) and not interventions)
        recovery = None
        if kind == "merge":
            gates = recovery_targets(layout, sign)
            if modern:
                route=PathArc(layout["outer_points"],True)
                branch=PathArc(layout["branches"][-1],False)
                _,end,_=arc_for_direction(route,branch,sign)
                gates=Checkpoints([(route.at(end+sign*d),route.tangent(end+sign*d)*sign,.037) for d in (.23,.33)]+[gates.targets[-1]])
            for t, x, y, h in samples:
                gates.update(dict(x=x, y=y, yaw=h), t)
            recovery = len(gates.times) == len(gates.targets) and not interventions
        replacement = None
        if kind == "replace" and run.get("loss_frame") in absent and run.get("return_frame") in reviewed_visible:
            lost, found = run["loss_frame"], run["return_frame"]
            if first <= lost < found <= last:
                lost_t = frames[lost]["capture_mono_s"]
                found_t = frames[found]["capture_mono_s"]
                interval = [q for q in span if lost <= q["frame"] < found]
                restarts = [q for q in span if q["frame"] >= found and q.get("command_pwm") and any(q["command_pwm"])]
                stop_acks = [q for q in rec if q["kind"] == "motor" and q.get("frame") == lost and q["left_pwm"] == q["right_pwm"] == 0]
                coast = stopping_distance(times, poses, stop_acks[0]["mono_s"], found_t) if stop_acks else None
                delay = restarts[0]["command_sent_mono_s"] - found_t if restarts else None
                replacement = dict(stopped_on_first_loss=bool(stop_acks and interval and all(q.get("command_pwm") == [0., 0.] for q in interval)),
                                 restart_s=delay, stop_displacement_m=coast)
        r.update(lap=bool(r["lap"] and not interventions), visible_stops=sum(n in reviewed_visible for n in stop_ids),
                 unreviewed_stops=[n for n in stop_ids if n not in reviewed_visible and n not in absent],
                 false_go_on_labelled_frames=false_go, visible_mean_px=float(np.mean(errors)) if errors else None,
                 labelled_coordinate_count=len(errors), visible_coordinate_misses=missed, intervention=interventions,
                 kind=kind, sign=sign, slot=run.get("slot"), negative_pass=accepted_negative, merge_pass=recovery, replacement=replacement)
        if modern and kind=="lap":
            r["straight_output_s"]=straight_output_seconds(rec,{q["frame"]:q for q in span},times,np.asarray(poses),layout,expected_pwm)
        runs.append(dict(r, trial=trial_id, version=version, run_id=uid, start_pose=poses[0].tolist(), samples=samples))
    report = summarize(layout, runs, out)
    new = [r for r in runs if r["version"] == "auto"]
    laps = [r for r in new if r["kind"] == "lap"]
    merges = [r for r in new if r["kind"] == "merge"]
    replaces = [r["replacement"] for r in new if r["kind"] == "replace"]
    covered = {(r["slot"], r["sign"]) for r in laps if r["lap"]}
    pairs = [report["common_center_error"].get(r["trial"]) for r in laps]
    centers = bool(pairs) and all(p and p["shared_bins"] and p["start_distance_m"] <= meta["line_width_m"] and p["start_heading_deg"] <= 10
                                and all(p["candidate"][k] <= p["baseline"][k] for k in ("mean_mm", "p95_mm")) for p in pairs)
    counts = sum(r["labelled_coordinate_count"] for r in laps)
    mean = sum((r["visible_mean_px"] or 0) * r["labelled_coordinate_count"] for r in laps) / counts if counts else None
    criteria = dict(six_laps=covered == {(i, s) for i in (1, 2, 3) for s in (-1, 1)} and all(r["lap"] for r in laps),
                  uninterrupted=bool(laps) and all(not r["visible_stops"] and not r["unreviewed_stops"] and not r["wrong_branch_entries"] for r in laps),
                  center_nonregression=bool(centers), visible_mean_below_13=bool(mean is not None and mean < 13),
                  merge_to_next_corner={r["sign"] for r in merges if r["merge_pass"]} == {-1, 1} and all(r["merge_pass"] for r in merges),
                  ten_off_track=len([r for r in new if r["kind"] == "negative"]) >= 10 and all(r["negative_pass"] for r in new if r["kind"] == "negative"),
                  stop_and_restart=bool(replaces) and all(r and r["stopped_on_first_loss"] and r["stop_displacement_m"] is not None
                                                          and r["restart_s"] is not None and r["restart_s"] <= 1. for r in replaces))
    if modern:
        criteria["straight_actual_pwm"]=bool(laps) and all(r["straight_output_s"]>=.5 for r in laps)
    required=[v for k,v in criteria.items() if not modern or k!="center_nonregression"]
    sim_pass=sim["all_laps"] and (sim["all_rejoined_by_next_corner"] if modern else sim["all_merges"])
    save(out/"physical_acceptance.json",dict(physical=True,pwm=expected_pwm,run_ids=sorted(uids),
         model_sha256=model_sha,controller_sha256=spec.get("controller_sha256"),physical_criteria=criteria,
         all_physical_criteria_met=all(required),simulation_laps_and_merge=bool(sim_pass),adoption_criteria_met=bool(all(required) and sim_pass),visible_mean_px=mean))
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    q = sub.add_parser("sim")
    for key in ("profile", "candidate", "old_upload", "old_onnx", "out"):
        q.add_argument(key, type=Path)
    q = sub.add_parser("real")
    for key in ("manifest", "candidate", "sim_report", "out"):
        q.add_argument(key, type=Path)
    a = p.parse_args()
    if a.mode == "sim":
        simulated(a.profile, a.candidate, a.old_upload, a.old_onnx, a.out)
    else:
        physical(a.manifest, a.candidate, a.sim_report, a.out)
