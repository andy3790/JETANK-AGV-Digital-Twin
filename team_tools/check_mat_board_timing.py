"""Compare two controllers using each measured Jetson replay clock and the same field motor return delays."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2
import numpy as np

from evaluate_mat_drive import command, new_control, real_log, runner, tested_identity
from field_recordings import load, records, save, sha, timing
from field_trials import MatCamera, trial
from image_follow_data import PRIOR


def make_clocks(study, dest, board):
    measured = load(board / "bench_steering.json")
    identity = tested_identity("steering", study)
    if measured["controller"] != identity["controller_sha256"] or measured["model"] != identity["model_sha256"]:
        raise ValueError("Different board firmware or weights")
    if len(measured["cycles"]) != 3 or not measured.get("widget_updates_received"):
        raise ValueError("Finish the three Jupyter replays first")
    frames, acknowledgements, _ = timing(records(real_log()))
    counts = [row["frames"] for row in measured["cycles"]]
    if counts != [len(frames)] * 3:
        raise ValueError("Unmatched replay frames")
    clocks = []
    raw = board / "latency_steering.npz"
    with np.load(raw) as arrays:
        for repetition in range(1, 4):
            measured_ms = arrays["run_" + str(repetition)][:, 3]
            pairs = []
            early_returns = []
            for index in range(1, len(frames)):
                previous, current = frames[index-1:index+1]
                interval = (current["camera_pts_ns"] - previous["camera_pts_ns"]) * 1e-9
                response = acknowledgements[current["frame"]]["mono_s"] - current["command_sent_mono_s"]
                if interval <= 0 or current["frame"] != previous["frame"] + 1:
                    raise ValueError("Invalid camera or driver timing")
                # The sender records its timestamp after the pipe write. A concurrent early acknowledgement
                # has no additional measurable wait between the two timestamps.
                if response < 0:
                    early_returns.append(response)
                pairs.append([interval, float(measured_ms[index]) / 1000. + max(0., response)])
            clock = dest / ("clock_" + str(repetition) + ".json")
            save(clock, dict(pairs=pairs, source_latency_sha256=sha(raw), field_log_sha256=sha(real_log()),
                             measurement="Jetson capture-to-send replay plus original per-frame nonnegative send-to-driver return",
                             early_driver_stamps=len(early_returns), minimum_early_stamp_ms=1000*min(early_returns,default=0.), repetition=repetition))
            clocks.append(clock)
    return clocks


def run_one(args):
    study, dest, clock, name, start = args
    cv2.setNumThreads(1)
    original = load(start)
    profile = load(PRIOR)
    profile["timing_pairs"] = load(clock)["pairs"]
    camera = MatCamera(profile)
    ctl, model = new_control(name, study), runner(study, name)
    def drive(rgb, capture, delay):
        return command(ctl, model, rgb, .40, capture + delay, capture)
    pose = dict(zip(("x", "y", "yaw"), original["start_pose"]))
    direction = 1 if original["trial"].endswith("_fwd") else -1
    result = trial(camera, profile, drive, pose, direction, original["seed"], "lap", [])
    if original["first_rgb"] != result["first_rgb"]:
        raise ValueError("Different starting camera image")
    result.update(tested_identity(name, study), name=name, trial=original["trial"], pwm=.40,
                  seed=original["seed"], first_image_reference=original["first_rgb"], clock_sha256=sha(clock), physical=False)
    save(dest/clock.stem/name/start.name, result)
    return result["lap"]


def compare(study, dest, workers, board=None):
    from summarize_mat_drive import paired, read_runs, stats
    clocks = make_clocks(study, dest, board or study/"device")
    starts = sorted((study/"simulation/independent/nominal/steering").glob("lap_*.json"))
    if len(starts) != 6:
        raise ValueError("Expected three starts in both directions")
    tasks = [(study, dest, clock, name, start) for clock in clocks
             for name in ("released_matched", "steering") for start in starts]
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(run_one, tasks))
    summary = {}
    for clock in clocks:
        old, new = (read_runs(dest/clock.stem/name) for name in ("released_matched", "steering"))
        summary[clock.stem] = dict(previous=stats(old), candidate=stats(new), common=paired(old, new))
    save(dest/"summary.json", summary)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("study", type=Path)
    ap.add_argument("dest", type=Path)
    ap.add_argument("--board", type=Path)
    ap.add_argument("--workers", type=int, default=4)
    arg = ap.parse_args()
    print(compare(arg.study, arg.dest, arg.workers, arg.board))
