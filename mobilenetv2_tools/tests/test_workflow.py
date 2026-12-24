import json
import subprocess
from pathlib import Path

import pytest

from jetank_ml.common import ROOT, file_hash, read_json, write_json
from jetank_ml import workflow
from jetank_ml.notebook import TrainingSession


def plan_file(tmp_path, **changes):
    plan = read_json(ROOT / "workflows/collect_pilot.json")
    plan.update(changes)
    path = tmp_path / "plan.json"
    write_json(path, plan)
    return path


def test_plan_keeps_camera_and_source_unchanged(tmp_path, spec):
    path = ROOT.parent / "virtual_track/config.json"
    before = file_hash(path)
    source = read_json(path)
    configured, report = workflow.collection_plan(plan_file(tmp_path), spec)
    for key in ("camera", "camera_response", "jpeg", "robot", "render", "appearance"):
        assert configured[key] == source[key]
    assert configured["track"]["routes"] == ["outer"]
    assert report["groups"] == 3 and report["collection_allowed"]
    assert file_hash(path) == before


def test_collection_overrides_do_not_edit_shared_plan(tmp_path, spec):
    path = plan_file(tmp_path)
    before = path.read_bytes()
    _, report = workflow.collection_plan(path, spec, count=48, seed=20261116)
    assert report["plan"]["count"] == 48 and report["plan"]["seed"] == 20261116
    assert report["groups"] == 6 and path.read_bytes() == before
    with pytest.raises(ValueError, match="complete"):
        workflow.collection_plan(path, spec, count=25)


@pytest.mark.parametrize("changes", [
    {"count": 16}, {"count": 25}, {"count": True}, {"scenarios": []},
    {"scenarios": ["lost", "lost"]}, {"route_id": "left_branch"},
    {"seed": -1}, {"timeout_minutes": 0}, {"timeout_minutes": 1441},
])
def test_invalid_plans_rejected(tmp_path, spec, changes):
    with pytest.raises(ValueError):
        workflow.collection_plan(plan_file(tmp_path, **changes), spec)


def test_fixed_camera_cannot_generate_clear_in_current_geometry(tmp_path, spec):
    _, report = workflow.collection_plan(plan_file(tmp_path, purpose="training"), spec)
    values = report["camera_coverage"]["nominal_no_occlusion_upper_bound"]
    assert values == pytest.approx({"left": 0.6288888888888889, "straight": 0.9352941176470588,
                                  "right": 0.6208425720620843})
    assert not report["collection_allowed"]


def test_readiness_missing_clear_blocks_full_training(spec, photo_root):
    path = photo_root / "mobilenetv2_tools" / "data/photo_v2_outer_split.jsonl"
    report = workflow.readiness(path, spec)
    assert not report["training_allowed"]
    assert sum(v["collision"]["clear"] for v in report["splits"].values()) == 0
    assert [report["splits"][s]["images"] for s in ("train", "val", "test")] == [16, 8, 8]
    with pytest.raises(ValueError, match="missing collision classes clear"):
        TrainingSession(path, mode="train")


def test_incomplete_source_cannot_be_prepared(tmp_path, spec):
    source = tmp_path / "source"
    write_json(source / "manifest.json", {"status": "interrupted", "requested_count": 24})
    (source / "labels.jsonl").write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="Only complete"):
        workflow.prepare_dataset(source, tmp_path / "prepared", spec)
    assert not (tmp_path / "prepared").exists()


@pytest.mark.parametrize("outcome", ["ok", "error", "timeout", "source_changed"])
def test_collection_process_lifecycle(tmp_path, monkeypatch, spec, outcome):
    simulator = tmp_path / "simulator"
    simulator.mkdir()
    (simulator / "launch.py").write_text('def find_blender(explicit=None): return "mock-blender.exe"\n', encoding="utf-8")
    collector = simulator / "collect.py"
    collector.write_text("# fake collector\n", encoding="utf-8")
    monkeypatch.setattr(workflow, "SIMULATOR", simulator)
    processes, prepared = [], []

    class Process:
        def __init__(self, command, **kwargs):
            self.command, self.waits, self.terminated = command, 0, False
            processes.append(self)
        def wait(self, timeout):
            self.waits += 1
            if outcome == "timeout" and self.waits == 1:
                raise subprocess.TimeoutExpired("mock-blender", timeout)
            if outcome == "source_changed":
                collector.write_text("# edited during render\n", encoding="utf-8")
            return 1 if outcome == "error" else 0
        def terminate(self):
            self.terminated = True
        def kill(self):
            self.terminated = True

    def prepare(*args):
        prepared.append(args)
        return {"manifest": "fixture.jsonl", "training_allowed": False}
    monkeypatch.setattr(workflow.subprocess, "Popen", Process)
    monkeypatch.setattr(workflow, "prepare_dataset", prepare)
    output = tmp_path / "job"
    if outcome == "ok":
        assert workflow.collect(plan_file(tmp_path), output, spec)["manifest"] == "fixture.jsonl"
    else:
        with pytest.raises((RuntimeError, subprocess.TimeoutExpired)):
            workflow.collect(plan_file(tmp_path), output, spec)
        assert not prepared
    assert read_json(output / "status.json")["state"] == ("complete" if outcome == "ok" else "failed")
    assert "--no-depth" not in processes[0].command
    assert "--background" in processes[0].command
    assert processes[0].terminated == (outcome == "timeout")


def test_repeat_step_reuses_results_and_detects_changes(tmp_path):
    session = TrainingSession.__new__(TrainingSession)
    session.directory, session.signature, session.fingerprints = tmp_path, "test", {}
    output = tmp_path / "artifact.bin"
    calls = []
    def action():
        calls.append(1)
        output.write_bytes(b"unchanged")
        return {"ok": True}, [output]
    assert session._step("sample", action) == session._step("sample", action)
    assert len(calls) == 1
    output.write_bytes(b"modified")
    with pytest.raises(ValueError, match="Completed step changed"):
        session._step("sample", action)
