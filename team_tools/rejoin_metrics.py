"""Score observed bottom-contact recovery in a real JETANK camera and command log."""
import argparse
import gzip
import json
from pathlib import Path
from statistics import median


def score(frames):
    """Time only consecutive moving frames with a measured bottom at the same slider."""
    result = {}
    previous = None
    episode = None
    in_band_since = None
    for frame in frames:
        speed = frame["slider_pwm"]
        contact = (frame.get("track_observation") or {}).get("bottom_contact")
        if not contact or max(frame["command_pwm"]) <= 0.:
            previous = episode = in_band_since = None
            continue
        group = result.setdefault(speed, dict(observed_s=0., outside_40_s=0., episodes=[]))
        now = frame["capture_mono_s"]
        error = 111.5 - contact["x"]
        continuous = (previous is not None and previous[0] + 1 == frame["frame"] and speed == previous[1]
                      and 0. < now - previous[2] < .2)
        if continuous:
            dt = now - previous[2]
            group["observed_s"] += dt
            if abs(previous[3]) >= 40.:
                group["outside_40_s"] += dt
        else:
            episode = in_band_since = None
        if episode is None and abs(error) >= 40.:
            episode = dict(start=frame["frame"], side=1 if error > 0. else -1,
                           stable_entry_s=None, crossed_opposite_20=False)
            group["episodes"].append(episode)
            onset = now
        if episode is not None:
            if episode["side"] * error <= -20.:
                episode["crossed_opposite_20"] = True
            if abs(error) <= 20.:
                if in_band_since is None:
                    in_band_since = now
                if now - in_band_since >= .20:
                    episode["stable_entry_s"] = round(in_band_since - onset, 3)
                    episode["confirmed_frame"] = frame["frame"]
                    episode = in_band_since = None
            else:
                in_band_since = None
        previous = (frame["frame"], speed, now, error)
    for group in result.values():
        episodes = group["episodes"]
        times = [event["stable_entry_s"] for event in episodes if event["stable_entry_s"] is not None]
        group.update(observed_s=round(group["observed_s"],3), outside_40_s=round(group["outside_40_s"],3),
                     confirmed=len(times), interrupted=len(episodes)-len(times),
                     median_stable_entry_s=median(times) if times else None,
                     crossed_opposite_20=sum(event["crossed_opposite_20"] for event in episodes))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path)
    args = parser.parse_args()
    runs = {}
    for file in args.logs:
        opener = gzip.open if file.suffix == ".gz" else open
        with opener(file, "rt", encoding="utf8") as stream:
            runs[file.name] = score(event for event in map(json.loads, stream) if event["kind"] == "frame")
    print(json.dumps(runs, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
