"""Operations used by the local notebook. All paths are relative to the extracted kit."""
import csv
import io
import json
import math
import shutil
from pathlib import Path
import re
import subprocess
import sys
import time
from datetime import datetime
from uuid import uuid4

import numpy as np
from PIL import Image
import torch

HOME = Path(__file__).resolve().parent
sys.path.insert(0, str(HOME / "mobilenetv2_tools"))
from jetank_ml import team, workflow
from jetank_ml.common import (read_json, read_jsonl, write_json, contract, candidate_names,
                              resolve_image, file_hash)
from jetank_ml.data import validate, rebase_rows, save_manifest, metadata, require_collision_classes
from jetank_ml.learning import FrameDataset, accepted_clear, metrics, infer_dataset
from jetank_ml.motion import candidates
from jetank_ml.preprocess import preprocess, probabilities
import paired
from virtual_track import outcomes

DATA, RUNS = HOME / "data", HOME / "runs"
SPEC = contract(HOME / "mobilenetv2_tools/configs/contract_motion_v6.json")
torch.set_num_threads(min(torch.get_num_threads(), 6))
SCENES = dict(obstacle="정면 장애물", on_track="정상 진입", heading_error="비스듬한 진입",
              black_distractor="검은 물체와 가짜 선", left_departure="좌측 이탈", right_departure="우측 이탈",
              reverse="반대 방향", lost="경로 소실")


def new_id():
    return datetime.now().strftime("%y%m%d_%H%M%S") + "_" + uuid4().hex[:4]


def datasets():
    items = {"빠른 연습 · 24장": DATA/"01_starter/dataset.jsonl",
             "기본 학습 · 260장": DATA/"02_standard/dataset.jsonl"}
    for p in sorted(DATA.glob("*/ready.json"), reverse=True):
        info = read_json(p)
        items[f"추가 {p.parent.name} · {info['count']}장 · 시드 {info['seed']}"] = p.parent/"capture/prepared/dataset.jsonl"
    return items


def checkpoints():
    items = {}
    for p in sorted(RUNS.glob("*/complete.json"), reverse=True):
        for weight, label in (("balanced.pt", "검증 균형"), ("last.pt", "마지막"), ("candidate.pt", "회귀 검사 통과")):
            path = p.parent/"model"/weight
            if path.is_file():
                items[p.parent.name + " · " + label] = path
    return items


def summary(manifest):
    rows = read_jsonl(manifest)
    result = {}
    for split in ("train", "val", "test"):
        part = [r for r in rows if r["split"] == split]
        labels = [c for r in part for c, ok in zip(r["labels"]["collision"], r["labels"]["collision_valid"]) if ok]
        result[split] = [len({r["image_sha256"] for r in part}), len(part), labels.count(0), labels.count(1)]
    return result


def generate(scenes, groups, objects, brightness, seed, blender="", progress=print, backend="AUTO"):
    if not scenes or len(set(scenes)) != len(scenes) or not set(scenes) <= SCENES.keys():
        raise ValueError("장면을 한 가지 이상 선택하세요.")
    if not (3 <= groups <= 1000 and 0 <= seed < 2147483647 and
            0 <= objects[0] <= objects[1] <= 12 and .5 <= brightness[0] <= brightness[1] <= 1.5):
        raise ValueError("장수, 시드, 물체 수 또는 조명 범위를 확인하세요.")
    if seed in {20261116, 2026111697} or any(read_json(p)["seed"] == seed for p in DATA.glob("*/ready.json")):
        raise ValueError("이미 사용한 장면 시드입니다. 중복 방지를 위해 다른 숫자를 선택하세요.")
    root = DATA/new_id()
    config = read_json(HOME/"virtual_track/config.json")
    config["randomization"].update(obstacle_count=list(objects), illumination_gain_range=list(brightness))
    write_json(root/"scene.json", config)
    plan = dict(version=1, purpose="training", simulator_config=str(root/"scene.json"), route_id="outer",
                scenarios=list(scenes), count=groups*len(scenes), seed=seed, timeout_minutes=1440)
    write_json(root/"plan.json", plan)
    progress("Blender에서 장면을 준비하고 있습니다.")
    report = workflow.collect(root/"plan.json", root/"capture", SPEC, blender=blender or None, progress=progress, cycles_device=backend)
    write_json(root/"ready.json", dict(seed=seed, count=plan["count"]))
    return Path(report["manifest"])


def manifest_for(checkpoint):
    root = checkpoint.parent.parent
    return root / "dataset.jsonl"


def train(selected, title="", resume=None, progress=None, paired_epochs=0, paired_progress=None, **options):
    if not selected:
        raise ValueError("학습에 쓸 데이터 묶음을 선택하세요.")
    lr, decay = options.get("learning_rate",.001), options.get("weight_decay",.01)
    if not math.isfinite(lr) or lr <= 0 or not math.isfinite(decay) or decay < 0:
        raise ValueError("학습률은 0보다 크게, 가중치 감쇠는 0 이상으로 입력하세요.")
    if resume and paired_epochs:
        raise ValueError("팀 사진으로 사전 학습하려면 시작 가중치를 공통 초기값으로 선택하세요.")
    if options.get("device") == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA 장치를 찾지 못했습니다. 자동 또는 CPU를 선택하세요.")
    tag = re.sub(r"[^가-힣a-zA-Z0-9_-]", "", title)[:20]
    root = RUNS/(new_id() + ("_" + tag if tag else ""))
    output = root/"dataset.jsonl"
    rows, seen, sources = [], set(), []
    for path in selected:
        metadata(path, SPEC)
        batch = read_jsonl(path)
        keys = {r["image_sha256"] for r in batch}
        if seen & keys:
            raise ValueError("중복 이미지가 있는 묶음을 동시에 선택했습니다. 하나를 제외하세요.")
        seen.update(keys)
        rows.extend(rebase_rows(batch, path, output))
        sources.append(str(path.relative_to(HOME)))
    for split in ("train", "val"):
        try:
            require_collision_classes([r for r in rows if r["split"] == split], SPEC, split)
        except ValueError:
            raise ValueError("학습·검증에 통과 및 충돌 사례가 모두 필요합니다. 기본 학습 묶음도 함께 선택하세요.") from None
    if resume:
        previous = read_json(manifest_for(resume).with_suffix(".meta.json"))["provenance"]
        if not set(previous["sources"]) <= set(sources):
            raise ValueError("이전 실험의 분할을 유지하도록 해당 데이터도 함께 선택하세요.")
    save_manifest(output, rows, SPEC, {"sources": sources})
    del rows, batch
    initial = None
    if paired_epochs:
        validate(output, SPEC)
        initial = paired.initialize(root,paired_epochs,options.get("batch_size",16),options.get("device","auto"),
                                    options.get("seed",42),lr,decay,paired_progress)
    best = {"score":float("inf")}
    def track(epoch, step, total, loss, record):
        if record:
            c = record["validation"]["collision"]
            score = (c["blocked_to_clear_rate"] + c["false_stop_rate"])/2
            if score < best["score"]:
                shutil.copyfile(root/"model/last.pt", root/"model/balanced.pt")
                best.update(score=score,epoch=epoch)
        if progress:
            progress(epoch,step,total,loss,record)
    team.train_head("collision", output, resume_head=resume, output=root/"model",
                    progress=track, initial_visual=initial, **options)
    write_json(root/"complete.json", {"sources": sources, "balanced":best, "paired_epochs":paired_epochs})
    return root/"model/balanced.pt"


def evaluate(checkpoint, split="val"):
    if split not in ("val", "test"):
        raise ValueError("평가에는 검증 또는 시험 묶음을 선택하세요.")
    manifest = manifest_for(checkpoint)
    model, record, spec, _ = team._head(checkpoint)
    meta = metadata(manifest, spec)
    if record["kind"] != "collision" or meta["dataset_version"] != record["dataset_version"]:
        raise ValueError("학습 당시 데이터와 일치하는 충돌 헤드를 선택하세요.")
    validate(manifest, spec)
    ds = FrameDataset(manifest, spec, split)
    if not ds.rows:
        raise ValueError("선택한 분할에 평가 자료가 없습니다.")
    outputs = infer_dataset(model, ds, "cuda" if torch.cuda.is_available() else "cpu")
    prob = probabilities(outputs)[0]
    allowed = accepted_clear(prob, spec)
    stats = metrics(ds.rows, outputs, spec)["collision"]
    report = dict(split=split, checkpoint=file_hash(checkpoint), epoch=record["epoch"],
                  dataset_version=record["dataset_version"], split_version=record["split_version"],
                  thresholds=spec["thresholds"], metrics=stats, scenarios={},
                  images=len({r["image_sha256"] for r in ds.rows}), rows=len(ds.rows),
                  scope="Synthetic labelled motions only. No hardware qualification.")
    for key in sorted({r["scenario"] for r in ds.rows}):
        ids = [i for i, r in enumerate(ds.rows) if r["scenario"] == key]
        report["scenarios"][key] = metrics([ds.rows[i] for i in ids], tuple(o[ids] for o in outputs), spec)["collision"]
    root = checkpoint.parent.parent/"reports"/(new_id()+"_"+checkpoint.stem+"_"+split)
    root.mkdir(parents=True)
    examples = {}
    with (root/"predictions.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["장면 ID","상황","동작","현재 속도","현재 각속도","정답","통과 확률","충돌 확률","불명 확률","판정","결과"])
        for i, row in enumerate(ds.rows):
            for j, action in enumerate(candidate_names(spec)):
                label = row["labels"]
                if not label["collision_valid"][j]:
                    continue
                truth = label["collision"][j]
                status = "미탐" if truth == 1 and allowed[i,j] else "오정지" if truth == 0 and not allowed[i,j] else "일치"
                writer.writerow([row["id"],row["scenario"],action,*row["motions"][j][3:],
                                 spec["states"][truth], *prob[i,j], "통과" if allowed[i,j] else "정지",status])
                if status != "일치" and len(examples) < 40:
                    examples.setdefault((status, row["image_sha256"]), (resolve_image(manifest,row), action, prob[i,j].tolist(), row["motions"][j][3:]))
    write_json(root/"report.json", report)
    return root, report, examples


def export(checkpoint, report_path=None):
    reports = [checkpoint.parent/"history.json", checkpoint.parent.parent/"complete.json"]
    auxiliary = checkpoint.parent.parent/"paired.json"
    if auxiliary.exists():
        reports.append(auxiliary)
    if report_path and read_json(report_path)["checkpoint"] == file_hash(checkpoint):
        reports.append(report_path)
    path = checkpoint.parent.parent/"exports"/(new_id()+"_"+checkpoint.stem)/"collision_head.zip"
    team.export_head(checkpoint, path, reports=reports)
    return path


def photo(checkpoint, content, v, omega):
    with Image.open(io.BytesIO(content)) as image:
        if image.size != (224,224):
            raise ValueError("카메라와 동일한 224×224 JPG 또는 PNG를 선택하세요. 시야 보존을 위해 자동 자르기를 하지 않습니다.")
        rgb = np.asarray(image.convert("RGB"))
    net, _, spec, _ = team._head(checkpoint)
    with torch.inference_mode():
        out = net(torch.from_numpy(preprocess(rgb, spec)), torch.from_numpy(candidates(spec,[v,omega])[None]))
    prob = probabilities(tuple(x.numpy() for x in out))[0][0]
    return list(zip(candidate_names(spec), prob.tolist(), accepted_clear(prob, spec).tolist()))


def simulate(checkpoint, scenario, episodes, seconds, seed, blender="", progress=print, backend="AUTO", follow_line=True, no_random=False, placement="auto", steering=None, avoidance="avoid",
             course=None, gap_cm=30, first_open=0, probes=False):
    sys.path.insert(0, str(HOME/"virtual_track"))
    try:
        from launch import find_blender
        binary = find_blender(blender or None)
    finally:
        sys.path.pop(0)
    if course:
        from virtual_track.course import layout_for
        layout_for(course,seed,gap_cm,first_open)
        scenario, placement, steering, avoidance, no_random = "on_track", "legacy", "course", "stop", False
    if placement == "auto":
        placement = "block" if scenario in ("on_track","obstacle","reverse") else "required"
    if no_random:
        placement = "required"
    if placement not in ("block","side","required","legacy"):
        raise ValueError("장애물 배치 방식을 확인하세요.")
    if placement in ("block","side") and scenario not in ("on_track","obstacle","reverse"):
        raise ValueError("경로 시험은 정상 또는 반대 방향으로 진입할 때 선택하세요.")
    if avoidance == "road_only" and (steering != "rejoin" or placement != "required"
                                      or scenario not in ("on_track","reverse")):
        raise ValueError("도로 추종 단독 비교는 정상 진입이나 반대 방향에서 장애물 없음으로만 실행하세요.")
    root = checkpoint.parent.parent/"sim"/new_id()
    progress("충돌 헤드 ONNX 변환 및 출력 비교 중")
    study = team.export_study(checkpoint, root/"study")
    out = root/"drive"
    command = [binary, "--background", "--factory-startup", "--python-exit-code","1","--python",
               str(HOME/"virtual_track/evaluate_model.py"),"--","--model",study["model"],
               "--inference-python",sys.executable,"--output",str(out),"--scenarios",scenario,
               "--episodes",str(episodes),"--seconds",str(seconds),"--seed",str(seed),"--samples","4"]
    command.extend(["--render-backend", backend])
    if steering is None:
        steering = "rejoin" if follow_line else "fixed"
    if course:
        command.extend(["--course",course,"--gap-cm",str(gap_cm),"--first-open",str(first_open)])
        if probes:
            command.append("--probe-set")
    elif steering == "rejoin":
        command.extend(["--rejoin", "--avoidance", avoidance])
    elif steering == "tape":
        command.append("--line-assist")
    elif steering != "fixed":
        raise ValueError("조향 방식을 확인하세요.")
    if placement == "required":
        command.append("--no-random-obstacles")
    elif placement in ("block","side"):
        command.extend(["--test-obstacle", placement])
        progress("출발 위치와 예상 진행 거리에 맞춰 장애물과 선의 가시성을 확인합니다.")
    started = time.monotonic()
    frames = 0
    with (root/"blender.log").open("w", encoding="utf-8") as log, subprocess.Popen(
            command, cwd=HOME/"virtual_track", stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0)) as proc:
        try:
            for line in proc.stdout:
                log.write(line)
                if line.startswith("JETANK_CYCLES "):
                    progress(line.strip())
                if "No visible route obstacle and tape for seed" in line:
                    raise RuntimeError("장애물과 선이 함께 보이는 출발 위치를 찾지 못했습니다. 시험 시드를 바꿔 주세요.")
                if line.startswith("SIM_PLACEMENT "):
                    info = json.loads(line.split(" ",1)[1])
                    progress(f"경로상 {100*info['along_m']:.1f}cm 앞 · 장애물 {info['visible_pixels']}픽셀 확인")
                if line.startswith("SIM_PROBE "):
                    i, count = json.loads(line.split(" ",1)[1])
                    progress(f"색·형상 비교 {i}/{count} · 정지 카메라의 직진 후보 검사")
                    if i==count:
                        started = time.monotonic()
                if line.startswith("SIM_STEP "):
                    step = json.loads(line[9:])
                    frames += 1
                    avg = (time.monotonic()-started)/frames
                    remaining = max(0, (episodes-step["episode"])*seconds*10-step["step"])
                    note = outcomes.PHASES.get(step.get("phase"),"")
                    if step["action"] == "stop":
                        note = outcomes.REASONS.get(step["reason"], step["reason"])
                    progress(f"주행 {step['episode']+1}/{episodes} · {step['sim_time']:.1f}/{seconds}초 · "
                             f"{step['action']} · {note} · 평균 {avg:.2f}초/장 · 약 {avg*remaining:.0f}초 남음")
            if proc.wait():
                log.flush()
                detail = (read_json(out/"summary.json").get("error","") if (out/"summary.json").exists() else "")
                raise RuntimeError(f"가상 주행 오류 · {detail} · {root/'blender.log'}")
        except BaseException:
            if proc.poll() is None:
                proc.terminate()
            raise
    return out, read_json(out/"summary.json")
