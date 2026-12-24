"""Recorded results are reusable only when their full state sequence reproduces."""
import json
from pathlib import Path

from PIL import Image
import pytest

from baseline_training.replay_recording import replay
from sim_core import Episode, Recorder, EVALUATION_VERSION
from geometry import load_config


@pytest.fixture
def recording(tmp_path):
    frame = {"pose": dict(x=0., y=0., yaw=0.), "layout": {
        "points": [[0., 0.], [2., 0.], [2., 2.], [0., 2.]], "route_id": "outer"}}
    options = dict(seconds=.2, dt=.1, stall_seconds=8.)
    episode = Episode(frame, load_config(), [], **options)
    recorder = Recorder(tmp_path / "source", episode, {"model_hash": "fixture"}, options)
    command = dict(action="straight", reason="fixture", left_pwm=.3, right_pwm=.3)
    while not episode.termination:
        image = "frames/%06d.png" % episode.steps
        Image.new("RGB", (2, 2)).save(recorder.directory / image)
        recorder.append(episode.advance(command), [], image)
    recorder.finish()
    return recorder.directory


def test_replay_preserves_actual_inputs_and_checks_pose(recording, tmp_path):
    result = replay(recording, tmp_path / "replay")
    assert result["status"] == "complete" and result["steps"] == 2
    assert result["evaluation_version"] == EVALUATION_VERSION
    assert result["rendered_again"] is False
    assert (recording / "frames/000000.png").read_bytes() == (tmp_path / "replay/frames/000000.png").read_bytes()


@pytest.mark.parametrize("damage", ["pose", "truncated"])
def test_replay_rejects_changed_or_incomplete_trajectory(recording, tmp_path, damage):
    path = recording / "trajectory.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if damage == "pose":
        rows[0]["pose"]["x"] += .01
    else:
        rows.pop()
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    with pytest.raises((AssertionError, ValueError)):
        replay(recording, tmp_path / "replay")
    assert json.loads((tmp_path / "replay/summary.json").read_text())["status"] == "error"
