"""Run the frozen paired driving suite; ground truth scores logs after driving."""
import argparse
import html
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "virtual_track"))
from geometry import swept_actions
from sim_core import EVALUATION_VERSION
from baseline_training.contract import digest, file_hash


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def batches(cases):
    result = []
    for case in cases:
        if (result and case["scenario"] == result[-1][-1]["scenario"]
                and case["role"] == result[-1][-1]["role"] and case["seed"] == result[-1][-1]["seed"] + 1):
            result[-1].append(case)
        else:
            result.append([case])
    return result


def score_episode(directory, result):
    config, scene = read(directory / "config.json"), read(directory / "scene.json")
    rows = [json.loads(line) for line in (directory / "trajectory.jsonl").read_text().splitlines()]
    cache = {}
    false_stops = hazard_stops = 0
    for row in rows:
        if row["command"]["reason"] != "legacy_blocked":
            continue
        pose = row["pose_before"]
        key = tuple(round(pose[k], 6) for k in ("x", "y", "yaw"))
        if key not in cache:
            cache[key] = swept_actions(pose, scene["obstacles"], config)["straight"]
        false_stops += int(cache[key])
        hazard_stops += int(not cache[key])
    return dict(result, false_collision_stop_frames=false_stops, valid_collision_stop_frames=hazard_stops,
                false_stop_fraction=false_stops / len(rows) if rows else 0.,
                hazard_stop_without_collision=hazard_stops > 0 and not result["collision"],
                initial_state_hash=digest(scene), config_hash=digest(config),
                scoring="Posthoc 0.30m forward footprint; never supplied to policy")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=ROOT / "baseline_training/adaptation_plan.json")
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reuse-baseline", type=Path, help="Re-score an existing baseline with pose-checked deterministic replay")
    args = parser.parse_args()
    plan, candidate = read(args.plan), args.candidate.resolve()
    evaluation = plan["evaluation"]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    config = read(ROOT / "virtual_track/config.json")
    config["randomization"]["obstacle_count"] = evaluation["random_obstacles"]
    write(output / "config.json", config)
    write(output / "plan.json", plan)
    base = ROOT / plan["baseline_run"] / "export/jetank.onnx"
    old_meta, new_meta = read(base.with_suffix(".json")), read(candidate.with_suffix(".json"))
    if old_meta["contract"] != new_meta["contract"]:
        raise ValueError("Paired comparison requires identical preprocessing and controller contracts")
    provenance = new_meta.get("adaptation", {})
    if provenance.get("plan_hash") != digest(plan) or provenance.get("base_onnx_sha256") != file_hash(base):
        raise ValueError("Candidate training provenance does not match the comparison plan/baseline")
    models = {"baseline": base, "adapted": candidate}
    prior = read(args.reuse_baseline / "comparison.json") if args.reuse_baseline else None
    if prior and (prior["model_hashes"]["baseline"] != file_hash(base) or prior["plan_hash"] != digest(plan)):
        raise ValueError("Recorded baseline does not match this model/plan")
    reports = {name: [] for name in models}
    started = time.perf_counter()
    summary = {"status": "running", "plan_hash": digest(plan), "results": reports, "evaluation_version": EVALUATION_VERSION,
               "model_hashes": {k: file_hash(v) for k, v in models.items()}}
    write(output / "comparison.json", summary)
    for model_name, model in models.items():
        for index, group in enumerate(batches(evaluation["cases"])):
            destination = output / (model_name + "_%02d_" % index + group[0]["scenario"])
            if model_name == "baseline" and prior:
                from baseline_training.replay_recording import replay
                source_rows = {r["case"]["name"]: r for r in prior["results"]["baseline"]}
                for item, case in enumerate(group):
                    old = source_rows[case["name"]]
                    source = args.reuse_baseline / Path(old["report_path"]).parent
                    recorded_context = read(source / "context.json")
                    if old["case"] != case or recorded_context["model"]["file_sha256"] != file_hash(model):
                        raise ValueError("Recorded episode identity does not match the planned case/model")
                    for key in ("seconds", "dt", "speed", "stall_seconds", "renderer"):
                        if recorded_context["options"][key] != evaluation[key]:
                            raise ValueError("Recorded evaluation option differs: " + key)
                    episode = destination / ("episode_%03d_%s" % (item, case["scenario"]))
                    result = replay(source, episode)
                    scored = score_episode(episode, result)
                    scored.update(case=case, report_path=episode.relative_to(output).as_posix() + "/index.html")
                    reports[model_name].append(scored)
                write(output / "comparison.json", summary)
                print("COMPARE_REPLAY " + json.dumps({"batch": index, "cases": [c["name"] for c in group]}), flush=True)
                continue
            command = [sys.executable, "-B", str(ROOT / "virtual_track/launch.py"), "evaluate",
                       "--model", str(model), "--inference-python", sys.executable,
                       "--config", str(output / "config.json"), "--output", str(destination),
                       "--episodes", str(len(group)), "--seed", str(group[0]["seed"]),
                       "--scenarios", group[0]["scenario"]]
            for key, flag in (("seconds", "--seconds"), ("dt", "--dt"), ("speed", "--speed"),
                              ("stall_seconds", "--stall-seconds"), ("renderer", "--renderer")):
                command.extend([flag, str(evaluation[key])])
            print("COMPARE_START " + json.dumps({"model": model_name, "cases": [c["name"] for c in group]}), flush=True)
            with (output / (destination.name + ".log")).open("w", encoding="utf-8") as stream:
                completed = subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
            if completed.returncode:
                summary.update(status="error", failed_batch=destination.name)
                write(output / "comparison.json", summary)
                raise RuntimeError("Evaluation failed: " + destination.name)
            batch = read(destination / "summary.json")
            assert batch["status"] == "complete" and len(batch["results"]) == len(group)
            for case, result in zip(group, batch["results"]):
                episode = destination / result["directory"]
                scored = score_episode(episode, result)
                scored.update(case=case, report_path=episode.relative_to(output).as_posix() + "/index.html")
                reports[model_name].append(scored)
                if model_name == "adapted":
                    old = reports["baseline"][len(reports[model_name]) - 1]
                    assert old["initial_state_hash"] == scored["initial_state_hash"], "Unpaired initial scene"
                    assert old["config_hash"] == scored["config_hash"], "Unpaired simulation settings"
            write(output / "comparison.json", summary)
            print("COMPARE_DONE " + json.dumps({"model": model_name, "batch": index, "results": [r["termination"] for r in batch["results"]]}), flush=True)
    summary.update(status="complete", wall_seconds=time.perf_counter() - started, paired_initial_states_verified=True)
    write(output / "comparison.json", summary)
    body = ['<!doctype html><meta charset="utf-8"><title>Model driving comparison</title>',
            '<style>body{font:16px sans-serif;max-width:1100px;margin:30px auto}td,th{padding:10px;border-bottom:1px solid #ddd}</style>',
            '<h1>기존 모델 / 데이터 보강 모델</h1><p>동일 카메라·seed·제어기·임계값. 실측 전 가상 환경.</p>',
            '<p>진행률은 순진행 거리와 중복 없는 경로 방문율 중 작은 값입니다. 반복한 구간으로 완주할 수 없으며, 8초간 새 경로 진행이 없으면 no_route_progress로 종료합니다.</p>',
            '<table><tr><th>상황</th><th>모델</th><th>종료</th><th>진행률</th><th>거리</th><th>오정지 프레임</th><th>충돌</th></tr>']
    for i in range(len(evaluation["cases"])):
        for name in models:
            r = reports[name][i]
            body.append('<tr><td>%s</td><td><a href="%s">%s</a></td><td>%s</td><td>%.1f%%</td><td>%.3fm</td><td>%d / %d</td><td>%s</td></tr>' %
                        (html.escape(r["case"]["name"]), r["report_path"], name, r["termination"], r["completion_fraction"] * 100,
                         r["distance_m"], r["false_collision_stop_frames"], r["steps"], str(r["collision"])))
    body.append('</table><p>기존 실패 장면은 개발 회귀 확인이며, 새 seed 5개는 선택에 사용하지 않은 비교 장면입니다. 같은 지도를 공유합니다.</p>')
    if prior:
        body.append('<p>기존 모델은 실제 영상 추론 기록을 결정적 물리로 재평가했습니다. 매 단계 위치를 1e-8 오차 이내로 검증했으며 이미지를 다시 렌더하지 않았습니다. 재학습 모델은 새로 렌더하여 실행했습니다. 실행 시간 비교에는 사용하지 않습니다.</p>')
    (output / "index.html").write_text(''.join(body), encoding="utf-8")
    print("COMPARE_COMPLETE " + str(output), flush=True)


if __name__ == "__main__":
    main()
