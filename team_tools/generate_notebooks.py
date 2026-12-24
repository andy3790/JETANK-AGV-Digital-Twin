"""Generate clean team notebooks; never execute their training cells."""
import json
from pathlib import Path
from textwrap import dedent

ROOT = Path(__file__).resolve().parent


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": dedent(s).strip()+"\n"}


def code(s):
    return {"cell_type": "code", "metadata": {}, "source": dedent(s).strip()+"\n", "outputs": [], "execution_count": None}


BOOT = '''
from pathlib import Path
import sys, json
WORKSPACE = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p / "team_tools/reference/release.json").is_file())
sys.path.insert(0, str(WORKSPACE / "mobilenetv2_tools"))
print("작업 폴더:", WORKSPACE)
'''


def write(name, cells, kernel="python3"):
    path = ROOT / "notebooks" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    for i, c in enumerate(cells):
        c["id"] = "cell-%02d" % i
    value = {"cells": cells, "metadata": {"kernelspec": {"display_name": "JETANK team" if kernel == "jetank" else "Python 3", "language": "python", "name": kernel}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    path.write_text(json.dumps(value, ensure_ascii=False, indent=1)+"\n", encoding="utf-8")


def head(task, title):
    write(title + ".ipynb", [
        md(f"""# {title}: 독립 헤드 제작
        같은 고정 ImageNet 백본으로 `{task}` 헤드만 학습합니다. 상대 팀원의 결과가 필요하지 않습니다.
        공통 규격·백본을 수정하지 않고 데이터, 학습률, 에폭, 배치, 정규화 강도, 자기 헤드 이어 학습으로 개선하세요.
        먼저 `Data_Collection.ipynb`로 자기 데이터를 만드세요. 포함된 24장은 실행 예제입니다.
        이 파일은 학습을 기본 OFF로 둡니다. 설정 후 사람이 `RUN_TRAINING=True`로 바꿔 실행하세요."""),
        code(BOOT), code('''
        import torch
        from jetank_ml.team import load_reference, train_head, evaluate_head, export_head, export_study, simulate, new_run
        from jetank_ml.notebook import resolve_manifest, show_readiness, show_examples, show_history
        from jetank_ml.workflow import readiness
        torch.set_num_threads(4)
        _, _, SPEC, RELEASE, BACKBONE = load_reference()
        print(RELEASE)
        '''),
        code(f'''
        TASK = "{task}"
        MANIFEST = "latest"  # 또는 수집한 dataset.jsonl의 절대 경로
        EPOCHS = 20
        BATCH_SIZE = 16
        LEARNING_RATE = 0.001
        WEIGHT_DECAY = 0.01
        DEVICE = "auto"  # auto / cpu / cuda
        SEED = 42
        RESUME_HEAD = None  # 이전 자기 task의 candidate.pt 또는 last.pt. 백본은 그대로 고정.
        CHECKPOINT = None  # 기존 결과를 평가할 때 경로 입력
        RUN_TRAINING = False
        RUN_FINAL_TEST = False  # test 분할은 최종 선택 후 한 번 평가
        RUN_SIMULATION = False
        SIM_EPISODES, SIM_SECONDS, SIM_SEED = 8, 30, 20261210
        RUN_DIRECTORY = new_run(TASK)
        '''),
        code('''
        manifest = resolve_manifest(MANIFEST)
        audit = readiness(manifest, SPEC)
        show_readiness(audit)
        show_examples(manifest, 8)
        '''),
        md("""## 학습
        학습률은 실행 설정에 기록되며 공통 입출력 규격 해시를 바꾸지 않습니다.
        `candidate.pt`는 검증 회귀 조건을 통과한 후보, `last.pt`는 마지막 epoch입니다.
        후보가 없으면 마지막 결과로 진단할 수 있지만 성능 개선이 확인된 모델이라는 뜻은 아닙니다."""),
        code('''
        result = None
        if RUN_TRAINING:
            result = train_head(TASK, manifest, epochs=EPOCHS, batch_size=BATCH_SIZE,
                                learning_rate=LEARNING_RATE, weight_decay=WEIGHT_DECAY,
                                device=DEVICE, seed=SEED, resume_head=RESUME_HEAD, output=RUN_DIRECTORY)
            CHECKPOINT = result["candidate"] or result["last"]
            print(result)
            show_history(RUN_DIRECTORY)
        else:
            print("학습 OFF. 데이터 점검만 수행했습니다.")
        '''),
        code('''
        REVIEW = new_run(TASK + "_review")
        reports = []
        if CHECKPOINT:
            REVIEW.mkdir(parents=True)
            val_path = REVIEW / "metrics_val.json"
            print(evaluate_head(CHECKPOINT, manifest, "val", val_path))
            reports.append(val_path)
            if RUN_FINAL_TEST:
                test_path = REVIEW / "metrics_test.json"
                print(evaluate_head(CHECKPOINT, manifest, "test", test_path))
                reports.append(test_path)
        '''),
        md("""## 상대 헤드 없이 가상 주행 점검
        충돌 담당은 고정 중앙 목표점을, 도로 담당은 모든 동작 clear를 가정한 연구용 모델을 내보냅니다.
        실제 상대 헤드를 학습한 결과가 아니며, 완성 모델의 주행 성능으로 해석하지 마세요.
        충돌 담당은 장애물 미탐·오정지, 도로 담당은 도로 오차·이탈을 중심으로 봅니다.
        모델이 받는 입력에 장면 정답은 포함되지 않습니다. 두 헤드 결합 후에는 전체 상황으로 다시 평가합니다."""),
        code('''
        study = None
        if CHECKPOINT:
            study = export_study(CHECKPOINT, REVIEW / "study")
            print(study)
            if RUN_SIMULATION:
                scenarios = ["obstacle", "on_track", "heading_error", "black_distractor"] if TASK == "collision" else ["on_track", "left_departure", "right_departure", "heading_error", "reverse", "lost"]
                print(simulate(study["model"], REVIEW / "simulation", SIM_EPISODES, SIM_SECONDS, SIM_SEED, scenarios))
        '''),
        md("""## 팀원에게 전달 / 실차 카메라 점검
        아래 ZIP만 통합 담당자에게 전달하면 됩니다. 백본은 새로 보내거나 수정하지 않습니다.
        자기 PC의 학습 데이터, 결과, seed와 실패 사례는 별도로 보관하세요.
        실차 카메라 점검은 `Jetank_Test.ipynb`에서 연구용 ONNX로 수행할 수 있습니다. 실차 자동 주행은 현재 v6에서 보류됩니다."""),
        code('''
        if CHECKPOINT:
            delivery = export_head(CHECKPOINT, REVIEW / (TASK + "_head.zip"), reports)
            print("전달 파일:", delivery["path"])
            print("SHA256:", delivery["sha256"])
        ''')])


def generate():
    head("collision", "Collision_Head")
    head("road", "Road_Head")
    write("Data_Collection.ipynb", [
        md("""# Agent와 시뮬레이터로 데이터 생성
        `team_tools/prompts`의 역할별 요청문을 agent에 전달하거나 이 노트북에서 실행합니다.
        수집은 학습을 수행하지 않습니다. 원본 파일을 덮어쓰지 않고 매번 새 폴더를 만듭니다.
        `COUNT`는 상황 수의 배수이며 적어도 세 묶음이 필요합니다."""), code(BOOT),
        code('''
        from jetank_ml.common import contract
        from jetank_ml.workflow import collection_plan, collect, unique_run
        from jetank_ml.notebook import show_readiness
        profile_file = WORKSPACE / "package_profile.json"
        role = json.loads(profile_file.read_text(encoding="utf-8"))["role"] if profile_file.exists() else "collision"
        PLAN = WORKSPACE / "team_tools/plans" / ("road.json" if role == "road" else "collision.json")
        COUNT = 96
        SEED = 20261201
        RUN_COLLECTION = False  # Blender 촬영을 시작하려면 True
        SPEC = contract(WORKSPACE / "mobilenetv2_tools/configs/contract_motion_v6.json")
        _, plan_report = collection_plan(PLAN, SPEC, count=COUNT, seed=SEED)
        print(plan_report)
        '''), code('''
        if RUN_COLLECTION:
            output = unique_run("team_collection")
            result = collect(PLAN, output, SPEC, count=COUNT, seed=SEED)
            show_readiness(result)
            print("라벨 검토:", result["gallery"])
            print("이후 헤드 노트북 MANIFEST='latest' 사용:", result["manifest"])
        else:
            print("수집 OFF. 계획 검사만 수행했습니다.")
        '''), md("""## 보강과 평가
        같은 맵/비슷한 프레임만 반복하지 말고 실패 사례의 물체 종류·배치·도로 이탈·조명을 보강하세요.
        같은 사진의 5개 속도 조건은 독립 사진 5장이 아닙니다. train/val/test는 세션별로 분리됩니다.
        본 학습용 증강과 최종 시험용 seed/장면은 분리해서 관리하세요. 기존과 새 데이터를 합칠 때는 `toolkit.py split`을 사용해 이미지·장애물 중복 검사를 통과시키세요.
        수동 배치한 Blender 장면은 PJT8 패널의 저장 기능으로 수집하고 `workflow.py prepare`로 변환합니다.""")])
    write("Integration.ipynb", [
        md("""# 헤드 결합과 최종 평가
        `team_tools/inbox/collision_head.zip`, `road_head.zip`을 배치합니다.
        공통 백본·계약·역할·가중치 해시를 검사한 뒤 결합합니다. 단독 연구용 ONNX는 결합 입력이 아닙니다.
        공동 미세 조정은 선택 사항이며 별도 산출물로 저장합니다. 변경된 백본의 헤드를 기존 팀 릴리스에 섞지 않습니다."""), code(BOOT),
        code('''
        import torch
        from jetank_ml.team import load_reference, merge_deliveries, simulate, new_run
        from jetank_ml.notebook import resolve_manifest
        from jetank_ml.learning import evaluate, train
        from jetank_ml.artifacts import export_onnx, reference_pack, run_onnx, compare_packs
        from jetank_ml.common import write_json
        torch.set_num_threads(4)
        _, _, SPEC, RELEASE, _ = load_reference()
        COLLISION_ZIP = WORKSPACE / "team_tools/inbox/collision_head.zip"
        ROAD_ZIP = WORKSPACE / "team_tools/inbox/road_head.zip"
        MANIFEST = "latest"  # 최종 검증용 별도 데이터 권장
        RUN_MERGE = False
        RUN_JOINT_TUNING = False
        JOINT_EPOCHS, BATCH_SIZE, HEAD_LR = 5, 16, 0.0001
        DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
        RUN_FINAL_TEST = False
        RUN_SIMULATION = False
        SIM_EPISODES, SIM_SECONDS, SIM_SEED = 8, 60, 20261220
        RUN = new_run("integration")
        MODEL = None
        manifest = resolve_manifest(MANIFEST)
        print(RELEASE)
        '''), code('''
        if RUN_MERGE:
            result = merge_deliveries(COLLISION_ZIP, ROAD_ZIP, RUN / "merged.pt")
            MODEL = result["checkpoint"]
            print(result)
            print(evaluate(MODEL, manifest, SPEC, "val", output=RUN / "merged_val.json"))
        else:
            print("결합 OFF. 전달 ZIP과 설정을 확인하세요.")
        '''), code('''
        if MODEL and RUN_JOINT_TUNING:
            result = train("joint", MODEL, manifest, SPEC, RUN / "joint", epochs=JOINT_EPOCHS,
                           batch_size=BATCH_SIZE, device=DEVICE, learning_rate=HEAD_LR)
            if result["candidate"]:
                MODEL = result["candidate"]
            print("선택:", MODEL, "(검증 회귀가 있으면 결합 모델 유지)")
        if MODEL and RUN_FINAL_TEST:
            print(evaluate(MODEL, manifest, SPEC, "test", output=RUN / "final_test.json"))
        '''), code('''
        EXPORT = RUN / "export"
        if MODEL:
            print(export_onnx(MODEL, EXPORT / "jetank.onnx", SPEC))
            print(reference_pack(MODEL, manifest, EXPORT / "reference.npz", SPEC))
            print(run_onnx(EXPORT / "jetank.onnx", EXPORT / "reference.npz", EXPORT / "onnx.npz"))
            parity = compare_packs(EXPORT / "reference.npz", EXPORT / "onnx.npz", SPEC, manifest)
            write_json(EXPORT / "parity.json", parity)
            assert parity["passed"]
            print(parity)
        '''), code('''
        if MODEL and RUN_SIMULATION:
            print(simulate(EXPORT / "jetank.onnx", RUN / "simulation", SIM_EPISODES, SIM_SECONDS, SIM_SEED))
        '''), md("""## JETANK 인계
        `jetank.onnx`, `jetank.json`, `reference.npz`, `reference.json`을 같은 폴더에 복사하세요.
        `Jetank_Test.ipynb`에서 대상 장비의 TensorRT 엔진을 생성하고 카메라 추론을 검사합니다.
        엔진은 생성한 Jetson 환경에 종속됩니다. PC에서 만든 엔진을 재사용하지 마세요.
        엔진 출력 팩을 PC로 가져와 `compare_packs`로 비교할 수 있습니다.
        현재 v6의 실제 모터 제어는 자기 속도 공급·역방향/제동 보정·측후방 검증 후 연결해야 합니다.""")])
    write("Jetank_Test.ipynb", [
        md("""# 실제 JETANK: 환경·모델·카메라 시험
        번역본의 `jetbot.Camera` API를 사용합니다. 이 노트북은 `Robot()`을 생성하지 않습니다.
        보드/JetPack/엔코더가 미확인 상태이므로 먼저 환경을 수집합니다. PC용 Torch를 Jetson에 설치하지 마세요.
        장비의 기존 Jupyter/Python 또는 시스템 패키지를 상속한 `.venv-jetson`에서 실행하세요.
        이 노트북의 카메라 검사는 로봇이 정지한 상태를 가정합니다. 이동 중 속도를 0으로 가정해 주행하지 마세요."""), code(BOOT), code('''
        from jetank_ml.nano import probe
        environment = probe()
        print(json.dumps(environment, ensure_ascii=False, indent=2))
        '''), code('''
        from datetime import datetime
        from jetank_ml.common import write_json
        MODEL_DIR = WORKSPACE / "team_tools/inbox/device_model"
        ONNX = MODEL_DIR / "jetank.onnx"  # 단독 연구용이면 study.onnx
        ENGINE = MODEL_DIR / "jetank.engine"
        REFERENCE_PACK = MODEL_DIR / "reference.npz"  # 통합 PC 내보내기 결과
        RUN_ENGINE_BUILD = False
        RUN_REFERENCE_TEST = False
        RUN_CAMERA_TEST = False
        CAMERA_SOURCE = "jetbot"  # 번역본과 동일. 선택: gstreamer
        SECONDS = 20
        OUTPUT = WORKSPACE / "team_tools/outbox" / datetime.now().strftime("jetank_%Y%m%d_%H%M%S_%f")
        write_json(OUTPUT / "environment.json", environment)
        '''), code('''
        if RUN_ENGINE_BUILD:
            from jetank_ml.nano import build_engine
            print(build_engine(ONNX, ENGINE))
        if RUN_REFERENCE_TEST:
            from jetank_ml.nano import run_pack
            print(run_pack(ENGINE, REFERENCE_PACK, OUTPUT / "tensorrt.npz"))
        '''), code('''
        if RUN_CAMERA_TEST:
            from jetank_ml.device_check import camera_check
            from IPython.display import display, clear_output
            from PIL import Image, ImageDraw
            def show(rgb, result):
                frame = Image.fromarray(rgb)
                draw = ImageDraw.Draw(frame)
                for (x, y), visible in zip(result["waypoints_px"], result["waypoint_visible"]):
                    if visible >= 0.5:
                        draw.ellipse((x-3,y-3,x+3,y+3), fill="red")
                clear_output(wait=True)
                display(frame.resize((448,448)))
                print(result)
            print(camera_check(ENGINE, OUTPUT / "camera", SECONDS, display=show, source=CAMERA_SOURCE))
        '''), md("""## 실차 자동 주행과 부팅 실행
        현재 v6는 카메라 추론까지 시험할 수 있습니다. 엔코더/오도메트리의 현재 속도,
        좌우 궤도 양방향 속도-PWM 및 제동 거리, 카메라·측후방 여유 검증이 있어야 실제 주행을 연결할 수 있습니다.
        `team_tools/run_jetank.py`는 기본 `probe`이며 `camera`도 모터를 사용하지 않습니다.
        `--mode drive`는 기존 보정 검사로 진입하며 v6에서는 거부됩니다. 이 검사를 우회하지 마세요.
        `jetank.service.example`은 미설치 상태의 환경 진단 예제입니다. 최종 실차 주행 검증 후에만 주행 엔트리로 확장하고 부팅 등록하세요.""")])


if __name__ == "__main__":
    generate()
