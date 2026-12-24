"""Offline comparison with the six v12 recordings. No device or notebook imports."""

import argparse
import ast
import gzip
from itertools import chain
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

from agv_system.control import Message, State
from .demo import Scenario, violations
from .rejoin import RejoinModel, SOURCE

SESSIONS = {"e70c5bbb": 1164, "f28c3539": 1037, "1c1de966": 48,
            "99dbb124": 1288, "e2bc4744": 433, "a0a1856c": 391}


def check_sources(runtime):
    """Check the build_mat_drive extraction boundary without running its worker."""
    def definitions(file):
        tree = ast.parse(file.read_text(encoding="utf8"))
        return {n.name: ast.dump(n) for n in tree.body
                if isinstance(n, (ast.FunctionDef, ast.ClassDef))}

    for name in ("mat_ui.py", "mat_runtime.py", "mat_drive.py", "mat_context.py"):
        if (SOURCE / name).read_text(encoding="utf8") != (runtime / name).read_text(encoding="utf8"):
            raise ValueError(name)
    hardware = definitions(runtime / "drive_hardware.py")
    for file, names in [
        ("jetank_setup", ("_build_core", "motor_lock")), ("field_panel", ("MaskRunner",)),
        ("road_lab", ("initialize_pose", "Camera", "motor_worker")),
        ("mat_drive", ("inner_reverse_limit",)),
        ("auto_track", ("image_stripe", "trace_stripe")),
        ("image_follow", ("edge_pigment", "bright_stripe", "visible_path")),
    ]:
        original = definitions(SOURCE / (file + ".py"))
        deployed = definitions(runtime / (file + ".py")) if file in ("auto_track", "image_follow") else hardware
        for name in names:
            if deployed[name] != original[name]:
                raise ValueError("extracted definition changed: " + name)


def images(folder):
    with gzip.open(next(folder.glob("*.jsonl.gz")), "rt", encoding="utf-8-sig") as log, \
            ZipFile(next(folder.glob("*.clips.zip"))) as clips:
        for line in log:
            row = json.loads(line)
            if row["kind"] == "frame":
                data = clips.read("frames/%08d.png" % row["frame"])
                yield row, cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


def replay(folder, model):
    rows = images(folder)
    first, bgr = next(rows)
    origin = int(first["capture_mono_s"] * 1000) - 100
    clock_s = [0.]

    def factory():
        return model.new_policy(seconds=lambda: clock_s[0])

    sim = Scenario(factory, boot=folder.name, ceiling=first["slider_pwm"], origin=origin)
    with sim.service:
        sim.auto(first["slider_pwm"])
        report = compare(sim, model, clock_s, first, bgr, rows)
    cycles = list(sim.history())
    report["inhibits"] = [r.reason for c in cycles for r in c.result.records if r.type == "INHIBIT"]
    report["violations"] = violations(cycles)
    if (report["frames"] != SESSIONS[folder.name] or report["violations"] or any(sim.motor.pwm)
            or any(w.reason == "rejected" for c in cycles for w in c.outputs)
            or sum(bool(any(w.pwm)) for c in cycles for w in c.outputs) != report["nonzero"]
            or report["service_pwm_diff"] or report["cause_diff"] or report["rejoin_diff"]
            or report["pwm_exact"] != report["frames"]
            or any(c.result.status.state in (State.FAULT, State.LINK_LOST) for c in cycles)):
        raise AssertionError(report)
    return report


def compare(sim, model, clock_s, first, first_bgr, rows):
    def ms(stamp):
        return int(1000 * stamp) - sim.origin

    # The unmodified policy runs independently even after the service is blocked.
    original = model._module.MatDrive(model._profile)
    errors = []
    cause_diff = rejoin_diff = active = suppressed = reverse = service_diff = 0
    changes = []
    last_echo = 52
    for i, (row, bgr) in enumerate(chain([(first, first_bgr)], rows), 1):
        speed = row["slider_pwm"]
        captured, control = row["capture_mono_s"], row["control_mono_s"]
        original.frame_mask, original.frame_turn = model.predict(bgr)
        pair, _ = original.step(bgr, speed, control, captured)
        pwm = model._module.limit_drive_speed(*(pair or (0., 0.)), speed)
        pwm = [round(float(x), 6) for x in pwm]

        # Same relative timing on the virtual AGV clock, with a synthetic remote
        # echo. No action, decision, path or label from the log goes to the policy.
        clock_s[0] = control
        events = ()
        if ms(control) - last_echo >= 100:
            last_echo = ms(control)
            events = (sim.echo(),)
        cycle = sim.frame(ms(control), row["frame"], bgr, capture=ms(captured),
                          pts=row["camera_pts_ns"], sent=ms(row["command_sent_mono_s"]),
                          events=events, capture_s=captured)
        state = cycle.result.status.state
        if not changes or state != changes[-1][1]:
            changes.append((i, state))
        # Score after prediction and dispatch only.
        errors.append(max(abs(a - b) for a, b in zip(pwm, row["command_pwm"])))
        cause_diff += original.cause != row["control_cause"]
        rejoin_diff += (original.choice or {}).get("rejoin_state") != (row["decision"] or {}).get("rejoin_state")
        if any(sim.motor.pwm):
            active += 1
            service_diff += list(sim.motor.pwm) != row["command_pwm"]
        reverse += min(sim.motor.pwm) < 0
        suppressed += bool(any(row["command_pwm"]) and not any(sim.motor.pwm))
    return dict(session=sim.boot, frames=len(errors), cause_diff=cause_diff,
                rejoin_diff=rejoin_diff, pwm_exact=errors.count(0.), max_abs_pwm_delta=max(errors),
                nonzero=active, reverse=reverse, held_from_log=suppressed, transitions=changes,
                service_pwm_diff=service_diff)


def switch(folder, model):
    """Inject mode changes into recorded images. These commands are synthetic."""
    sim = Scenario(model.new_policy, boot="switch")
    with sim.service:
        sim.auto()
        sequence = []
        for i, (_, bgr) in enumerate(images(folder), 1):
            ms = 50 + 50 * i
            sim.frame(ms, i, bgr)
            if i == 3:
                sim.mode(ms + 1, "MANUAL")
                sim.step(ms + 2)
            if i == 4:
                sim.step(ms + 1, sim.manual(1, i))
            if i == 5:
                old = sim.manual(2, i, .6, .25, True)
                sim.step(ms + 1, old)
            if i == 6:
                sim.mode(ms + 1, "AUTO")
                sim.step(ms + 2)
                sim.step(ms + 3, old, sim.echo())
            if i == 7:
                sim.start_auto(ms + 1, "second")
            sequence.append(sim.status.state)
            if i == 10:
                break
        sim.step(ms + 2, Message("cmd/stop", dict(op="STOP", command_id="finish", reason="END")))
        sim.step(ms + 3)
    cycles = list(sim.history())
    moves = [(w.permit.state, w.permit.frame_id) for c in cycles for w in c.outputs if any(w.pwm)]
    bad = violations(cycles)
    if (bad or moves != [(State.AUTO_ACTIVE, 3), (State.MANUAL_ACTIVE, 5), (State.AUTO_ACTIVE, 10)]
            or sim.status.state != State.STANDBY):
        raise AssertionError((moves, sequence, bad))
    return dict(session=folder.name, injected_modes=sequence, moves=moves, violations=bad)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("handoff", type=Path)
    args = parser.parse_args()
    base = args.handoff / "versions" / "12_rejoin_priority"
    check_sources(base / "runtime")
    cv2.setNumThreads(1)
    model = RejoinModel(base / "runtime")
    print(json.dumps(switch(base / "sessions" / "e70c5bbb", model)), flush=True)
    for key in SESSIONS:
        print(json.dumps(replay(base / "sessions" / key, model)), flush=True)


if __name__ == "__main__":
    main()
