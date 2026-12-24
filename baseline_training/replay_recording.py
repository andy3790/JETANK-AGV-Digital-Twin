"""Re-score recorded commands only when deterministic physics reproduces every pose."""
import json
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "virtual_track"))
from sim_core import Episode, Recorder, EVALUATION_VERSION
from baseline_training.contract import file_hash


def replay(source, destination):
    source, destination = Path(source), Path(destination)
    read = lambda name: json.loads((source / name).read_text(encoding="utf-8"))
    context, scene, config = read("context.json"), read("scene.json"), read("config.json")
    for asset, expected in context.get("asset_hashes", {}).items():
        if file_hash(Path(asset)) != expected:
            raise ValueError("Rendering asset changed since the recording: " + asset)
    options = context["options"]
    episode = Episode(scene["frame"], config, scene["obstacles"], options["seconds"], options["dt"], options["stall_seconds"])
    recorder = Recorder(destination, episode, context["model"], dict(options, execution="deterministic_replay", source_recording=str(source.resolve())))
    try:
        for line in (source / "trajectory.jsonl").read_text(encoding="utf-8").splitlines():
            if episode.termination:
                break
            old = json.loads(line)
            np.testing.assert_allclose([episode.pose[k] for k in ("x", "y", "yaw")],
                                       [old["pose_before"][k] for k in ("x", "y", "yaw")], atol=1e-8, rtol=0)
            row = episode.advance(old["command"], old["inference_ms"])
            np.testing.assert_allclose([episode.pose[k] for k in ("x", "y", "yaw")],
                                       [old["pose"][k] for k in ("x", "y", "yaw")], atol=1e-8, rtol=0)
            image = Path(old["image"])
            if len(image.parts) != 2 or image.parts[0] != "frames":
                raise ValueError("Unexpected image path in recording")
            shutil.copyfile(source / image, recorder.directory / image)
            recorder.append(row, old["outputs"], image.as_posix())
        if not episode.termination:
            raise ValueError("Recording ended before the revised criterion terminated; a fresh run is required")
        result = recorder.finish()
        result.update(execution="deterministic_replay", source_recording=str(source.resolve()),
                      source_trajectory_sha256=file_hash(source / "trajectory.jsonl"), rendered_again=False,
                      recorded_inference_timings=True, pose_tolerance_m_rad=1e-8, evaluation_version=EVALUATION_VERSION)
        (recorder.directory / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        recorder.write_html()
        return result
    except BaseException as exc:
        recorder.finish("error", str(exc))
        raise
