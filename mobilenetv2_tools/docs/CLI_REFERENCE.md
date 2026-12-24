# JETANK MobileNetV2 상세 명령 참고

이 문서의 상대 경로와 명령은 상위 mobilenetv2_tools 폴더를 기준으로 합니다. 처음 사용하는 경우 README.md와 notebooks/Jetank_Training.ipynb부터 시작하세요.

`../jetank_mobilenetv2_team_plan.md`의 **동일 백본 고정 → 헤드별 학습 → 결합 일치 검사 → 공동 미세 조정 → Nano 배포**를 실행하는 도구입니다. 기존 노트북과 원본 이미지, 가상 트랙 생성기는 수정하지 않습니다.

**새 기본값은 픽셀 3점 + 보이는 충돌 원인 v5입니다.** `toolkit.py`는 manifest/체크포인트가 있으면 해당 규격을 자동으로 읽고, 새 import/convert/init는 v5로 생성합니다. 아래 기존 파일과 미터 보정 예제를 재현할 때는 `--contract configs/contract.json`을 명시하세요. 새 사용법은 [PIXEL_WAYPOINTS.md](PIXEL_WAYPOINTS.md)를 참고하세요.

**이전 미터 규격 파일:** `annotation_collision.html`(실사진 100장), `annotation_road.html`(실사진 50장)을 브라우저로 열면 주석 작업을 시작할 수 있습니다. 저장한 JSON은 `apply-annotations`로 반영합니다. 사용법은 아래에 있습니다.

## 현재 준비된 것과 데이터의 한계

- `artifacts/shared_backbone.pt`: 공식 `IMAGENET1K_V2`, MobileNetV2 1.0 공통 백본. A/B가 **이 파일을 동일하게 공유**합니다. 백본 SHA256은 `f6444caaefab48a568f7e55daf496ecbdb13ec3a8944cb5225a5fd26f84b6ef3`입니다.
- `data/photo_v2_outer_split.jsonl`: 기존 가상 이미지 중 outer 경로 32장. 에피소드 단위로 train 16 / val 8 / test 8. 이미지·마스크·깊이 원본은 참조만 합니다.
- `data/real_collision_unlabeled.jsonl`, `data/real_road_unlabeled.jsonl`: 기존 실사진 150장. 예전 blocked/free와 픽셀 1점은 참고 정보만 보존하고 새 3경로·3목표점 라벨로 복제하지 않습니다. 원래 촬영 세션을 모르므로 모두 하나의 `legacy_unknown_session`으로 취급합니다.
- `runs/smoke_*`, `artifacts/smoke_*`: 각 단계 1 epoch / 최대 2 batch로 실행한 **배선·학습·변환 확인용**입니다. 완성 주행 모델이 아닙니다. 실행기는 이 체크포인트로 실제 모터 구동을 거부합니다.
- `reports/`: 테스트 결과, 작업별 평가, 변환 비교, 데이터 검사 결과.
- `reports/verification.json`: 최종 PC 검증 결과와 아직 실행하지 않은 실차 항목. `runs/verified_pc_210/`에 고정한 최신 PC 환경의 전체 흐름 확인 결과가 있습니다.

아래 기존 미터·관측 규격 예제의 96개 후보는 **blocked 36 / unknown 60 / clear 0**입니다. 새로 통과할 차체 영역의 바닥 관측률 최댓값은 좌 62.9%, 직진 93.5%, 우 62.1%로, 초기 clear 기준 98%에 못 미칩니다. 이 수치는 **현재 추정 가상환경**의 결과이며 실제 카메라 성능 측정값이 아닙니다. 이는 기존 관측 규격의 제한입니다. 현재 v5에서는 실제 차체 통과와 충돌 원인의 가시성을 구분하며, 이 98% 바닥 관측 기준을 적용하지 않습니다.

따라서 현재 데이터는 파이프라인 검증에 사용하고, 실제 카메라/차체 보정 후 관측 가능한 clear·blocked·unknown 예제를 더 수집해야 합니다. 장착/시야 때문에 여전히 후보 경로 전체를 볼 수 없다면, 후보와 장착 설정을 함께 재검토하거나 이후 시간 정보·추가 센서를 포함하는 별도 규격이 필요합니다. clear를 만들기 위해 관측 기준만 낮추지 마세요. 일반 collision/joint 학습은 train/val에 세 상태가 모두 없으면 시작하지 않습니다.

## PC 실행 환경

PC 의존성: Windows, Python 3.11.9, PyTorch 2.10.0 CPU, TorchVision 0.25.0, NumPy 1.26.4, ONNX 1.17.0, ONNX Runtime 1.20.1. 학습 PC에서는 해당 Torch/TorchVision과 맞는 CUDA 빌드를 사용할 수 있습니다. 초기 smoke 파일은 2.5.1/0.20.1에서 생성했고, 최종 검증에는 2.10.0/0.25.0을 사용합니다.

아래 명령은 **이 README가 있는 `pjt8/mobilenetv2_tools` 폴더**에서 실행합니다. 새 환경을 준비할 때:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-pc.txt
.\.venv\Scripts\Activate.ps1
python toolkit.py --help
```

현재 작업 PC에는 이미 `../../.validation/jetank_ml_venv`에 의존성을 설치했습니다. 재설치 없이 아래처럼 사용할 수 있습니다.

```powershell
& ..\..\.validation\jetank_ml_venv\Scripts\python.exe toolkit.py validate data/photo_v2_outer_split.jsonl
```

이후 예시의 `python`은 해당 가상환경 Python을 뜻합니다. 출력 데이터셋·모델·내보내기 파일은 기존 경로를 덮어쓰지 않으므로 재실행할 때 새 이름을 지정합니다. `train`의 같은 실행 폴더 안에서는 epoch별 `last.pt`와 검증 통과 시 `candidate.pt`만 갱신합니다.

## 도구 목록

| 작업 | 명령 | 담당 |
|---|---|---|
| 가상 데이터의 관측 가능한 라벨 변환 | `convert-sim` | A/B |
| 실사진 목록 생성, 원본 해시 보존 | `import-real` | A/B |
| 라벨/마스크/누수/규격 검사 | `validate` | A/B |
| 세션·장애물 개체 단위 병합/분할 | `split` | A/B |
| 오프라인 이미지 주석 화면 생성 | `annotate` | A/B |
| 주석 JSON 반영; 픽셀 v3는 보정 없이 저장, 미터 규격만 보정 필요 | `apply-annotations` | A/B |
| 차체 바닥 기준 카메라 외부 보정 | `calibrate-ground` | 공동 |
| 공식 백본 파일 생성 | `init-backbone` | 공동, 한 번 |
| 헤드 단독/통합 학습 | `train collision`, `train road`, `train joint` | A / B / B |
| 동일 백본 확인 및 수치 일치 검사 | `merge` | 공동 |
| 작업별·출처별·상황별 성능 평가 | `evaluate` | A/B |
| 동일 데이터에서 성능 회귀 비교 | `compare-metrics` | A/B |
| ONNX export + 검사 + PC 수치 비교 | `export-onnx` | A |
| 동일 검증 입력·출력 패키지 | `reference-pack` | A |
| PC ONNX로 같은 패키지 추론 | `run-onnx` | A |
| FP16/FP32 출력·작업 지표 비교 | `compare-packs` | A/B |
| 저장된 예측으로 제어기 재생 | `replay-control` | B |
| Nano 환경 조사 | `probe` | A |
| Nano에서 FP16 엔진 생성 | `build-engine` | A |
| Nano 패키지 추론 및 P95/P99 측정 | `run-engine` | A |
| Nano 카메라 전체 경로 측정, 선택적 실차 구동 | `camera-benchmark` | A/B |

각 명령의 인자는 `python toolkit.py <명령> --help`로 확인합니다. 공통 `--contract`와 `--threads`는 명령 **앞**에 둡니다.

## 1. 규격 확정과 데이터 준비

공유 규격은 `configs/contract.json`입니다. 원본 계획의 출력 이름·배열 순서·RGB 정규화·차체 좌표계를 그대로 사용합니다. 입력은 RGB 224×224, 다른 크기의 이미지는 자동 크롭/리사이즈하지 않고 오류를 냅니다. 라이브 BGR은 공통 전처리에서 한 번 RGB로 바꿉니다. 왜곡을 유지하며 학습 때 기하 변형/좌우 반전은 하지 않습니다.

초기값은 near/mid/far = 0.18/0.27/0.36m, 후보 길이 0.30m, 좌/우 총 회전 ±60°입니다. 목표점은 **지정 경로에서 차체에 가장 가까운 점 → 경로 진행 방향의 거리**로 선택합니다. 차체 길이/폭 0.26/0.20m 등은 기존 가상환경의 사진 추정값입니다. 실측 후 규격 버전과 데이터를 함께 갱신합니다. 전체 계약 JSON 해시가 데이터/백본/헤드/엔진을 묶으므로 값을 변경하면 이전 산출물과 자동으로 혼용되지 않습니다.

```powershell
python toolkit.py convert-sim ../virtual_track/datasets/jetank_photo_v2_80 data/new_outer.jsonl
python toolkit.py split data/new_outer.jsonl --output data/new_outer_split.jsonl
python toolkit.py validate data/new_outer_split.jsonl --report reports/new_data_audit.json
```

변환기는 원본의 omniscient `free_paths`를 학습 라벨로 복사하지 않습니다. 공유 후보 곡선으로 충돌을 다시 계산하고, fisheye 깊이와 semantic mask를 이용해 차체 높이에서 보이는 장애물 표면·새로 진입할 바닥 관측 범위를 확인합니다. 확인할 수 없으면 class 2입니다. 새 차체 바닥을 1.5cm 격자로 검사하는 초기 근사 규칙이며 실제 라벨 검토가 필요합니다. 로봇이 이미 점유한 초기 면적은 새 진입 영역에서 제외합니다.

각 JSONL 행에는 `labels` 아래 다음 값/마스크가 있습니다.

| 라벨 | 값 | 유효 마스크 |
|---|---|---|
| 충돌 | `[clear=0 / blocked=1 / unknown=2 / null] × 3` | `collision_valid` |
| 좌표 | `[[X_m,Y_m] 또는 null] × 3` | `waypoint_valid` |
| 목표점 가시성 | `[true / false / null] × 3` | `waypoint_visible_valid` |
| 도로 가시성 | `true / false / null` | `road_visible_valid` |

미주석은 `null + false`입니다. 판단 불가는 `2 + true`입니다. 안 보이는 목표점은 `waypoint_visible=false`를 학습하면서 `waypoint_valid=false`, 좌표는 null로 둡니다. 텐서 구성 때 사용하는 0 채움은 손실 마스크로 제외되며 0,0 정답을 뜻하지 않습니다.

## 2. 실사진 주석과 카메라 보정

```powershell
python toolkit.py import-real YOUR_CAPTURE_FOLDER data/session01.jsonl --session session01 --camera-version measured_camera_v1
python toolkit.py annotate data/session01.jsonl annotation_session01.html
```

HTML은 이미지를 포함하며 외부 서버로 전송하지 않습니다. 좌/직/우 상태, 3개 목표점 픽셀/가시성, 도로 가시성, 장애물 종류/개체 ID를 주석하고 JSON을 다운로드합니다. 작업 백업/복원을 지원합니다. 저장한 수정 행만 반영하므로 주석 도구에서 파일을 내보내는 것만으로 원본이 바뀌지 않습니다.

좌/직/우는 이미지 3분할이 아닙니다. HTML은 후보 경로를 이미지에 투영해 주지 않습니다. 실측 차체 경로와 장애물 관계를 판단할 근거가 없으면 clear/blocked를 추정하지 말고 unknown 또는 미주석으로 둡니다. 픽셀 3점 역시 계획의 거리 규칙에 맞는 위치를 주석해야 합니다.

카메라 K/D는 기존 `../virtual_track/calibrate_camera.py`의 체커보드 보정 도구 등을 이용해 **실제로 사용하는 224×224 출력 좌표계에 맞게** 구합니다. `configs/camera_calibration.template.json`의 K/D는 추정값이므로 그대로 `measured`로 바꾸면 안 됩니다. 실측 K/D와 버전을 기록한 뒤 외부 보정을 수행합니다.

차체 중심 원점/앞쪽 +X/왼쪽 +Y를 기준으로 바닥 기준점 좌표와 이미지 픽셀을 측정하여 `configs/ground_points.template.json` 형식으로 작성합니다. 한 직선에 놓이지 않은 fit 점 6개 이상과 별도 check 점 4개 이상이 필요합니다.

```powershell
python toolkit.py calibrate-ground configs/my_intrinsics.json configs/my_ground_points.json configs/measured_camera_v1.json
python toolkit.py apply-annotations data/session01.jsonl PATH_TO_DOWNLOADED_JSON data/session01_labeled.jsonl --camera configs/measured_camera_v1.json
```

외부 보정은 fisheye 광선을 이용한 평면 호모그래피/회전 행렬 추정이며, 별도 check 점에서 재투영 ≤2px 및 바닥 좌표 ≤1cm를 초기 통과 기준으로 씁니다. 기준은 팀이 측정 목적에 맞게 정해야 합니다. 근거 없이 측정 상태를 바꿔 주지 않습니다. `--camera` 없이 주석을 반영하면 픽셀은 저장하고 좌표 회귀 마스크를 꺼 둡니다. 이미 측정했던 점의 픽셀이 그대로이면 기존 미터 좌표를 보존합니다.

서로 다른 촬영 세션을 준비한 후 병합합니다. 동일 장애물 개체 ID를 공유하는 세션은 연결해 같은 split에 넣습니다. 종류를 통째로 보류하려면:

```powershell
python toolkit.py split data/session01_labeled.jsonl data/session02_labeled.jsonl data/session03_labeled.jsonl data/new_outer.jsonl --heldout-types bottle --output data/team_split.jsonl
```

종류 보류를 지정하지 않아도 세션/개체 누수와 동일 이미지의 split 중복을 검사합니다. 종류 이름은 자동 추론하지 않으므로 주석자가 일관되게 입력해야 합니다. 가상 데이터의 장애물 이름은 도형 종류이며 실물 종류와 동일한 의미가 아닙니다.

## 3. A/B 개별 학습 → 결합 → 공동 학습

이미 준비된 공통 백본을 복사해 공유하면 됩니다. 새로 만들 경우에만:

```powershell
python toolkit.py init-backbone artifacts/shared_backbone_v2.pt
```

공식 체크포인트 다운로드 캐시는 출력 폴더의 `torch_cache`에 저장합니다. `--random-init`는 네트워크 없는 구조 테스트 전용이며 실차 구동용으로 사용할 수 없습니다.

**아래 일반 학습은 새 라벨과 별도 검증 세션을 채운 `team_split.jsonl`이 준비된 후 실행합니다.** 현재 32장 데이터에는 clear가 없으므로 collision/joint 일반 학습을 거부하는 것이 정상입니다.

```powershell
# A: 충돌 헤드
python toolkit.py train collision artifacts/shared_backbone.pt data/team_split.jsonl runs/collision01 --epochs 30 --batch-size 16 --device cuda
# B: 도로 헤드
python toolkit.py train road artifacts/shared_backbone.pt data/team_split.jsonl runs/road01 --epochs 30 --batch-size 16 --device cuda
# 두 헤드가 같은 백본인지 확인하고 결합
python toolkit.py merge artifacts/shared_backbone.pt runs/collision01/candidate.pt runs/road01/candidate.pt artifacts/merged01.pt --manifest data/team_split.jsonl
# B: 후반 feature block 14~18과 두 헤드 공동 학습
python toolkit.py train joint artifacts/merged01.pt data/team_split.jsonl runs/joint01 --epochs 20 --batch-size 16 --device cuda
```

CPU는 `--device cpu`로 실행합니다. epoch 수는 예시이며 최적값이 아닙니다. `candidate.pt`는 작업별 지표가 기준 모델보다 악화하지 않은 epoch가 있을 때만 생성됩니다. 없으면 `history.json`을 보고 원인을 검토합니다. `last.pt`가 자동으로 최선의 모델인 것은 아닙니다.

백본 파라미터뿐 아니라 BatchNorm 누적 통계를 고정합니다. joint에서 후반 합성곱의 gradient는 허용하되 작은 혼합 데이터의 BN 통계는 계속 고정합니다. AdamW/LR은 계획의 초기값을 따릅니다. 손실은 유효 라벨 수로 평균하고 좌표는 손실 안에서 0.30m 기준으로 정규화합니다. 출력은 항상 미터입니다. 샘플링은 출처 → 주석 작업 종류 → 상황 순서로 균형을 맞추고 기록합니다. 밝기/대비/채도/약한 흐림 증강은 train에만 적용합니다.

체크포인트는 백본/전체 모델 해시, 계약, 초기 가중치, dataset/split 버전, 지표, 임계값을 포함합니다. 결합 시 다른 백본, 바뀐 BN 통계, 다른 계약, 개별 미세 조정 모델은 거부합니다. 교환용 파일은 `weights_only=True`로 읽으며 로더 문제가 수정된 PC 의존성을 고정했습니다. [PyTorch 공식 수정 공지](https://github.com/pytorch/pytorch/security/advisories/GHSA-63cw-57p8-fm3p).

```powershell
python toolkit.py evaluate artifacts/merged01.pt data/team_split.jsonl --report reports/merged01.json
python toolkit.py evaluate runs/joint01/candidate.pt data/team_split.jsonl --report reports/joint01.json --predictions reports/joint01_predictions.jsonl
python toolkit.py compare-metrics reports/merged01.json reports/joint01.json --report reports/joint01_regression.json
```

충돌 confusion matrix와 임계값 기반 blocked→clear/unknown→clear/false-stop, 유효 목표점 L2/P95 오차, 가시성 오류를 각각 기록합니다. 분모가 없으면 0%로 꾸미지 않고 null입니다. source/scenario/장애물 종류별 지표와 좌·직·우 지표를 분리하고, train에 없던 장애물 종류도 표시합니다. 여러 물체가 한 사진에 있으면 종류별 집계가 겹치며 객체 검출 지표를 뜻하지는 않습니다. `compare-metrics`는 동일 dataset/split/contract만 비교합니다. 현재 선택 규칙은 전체 작업 지표의 비악화 기준이며 모든 상황별 회귀까지 자동 승인하지 않습니다. 실제 완료 기준과 상황별 중요도는 팀이 정해야 합니다.

## 4. PC에서 ONNX/동일 입력 비교

긴 학습 전에도 `shared_backbone.pt`를 `--allow-untrained`로 내보내 Nano의 구조 지원부터 확인할 수 있습니다. 이 옵션은 모터 구동 승인이 아닙니다.

```powershell
python toolkit.py export-onnx artifacts/shared_backbone.pt artifacts/architecture_probe.onnx --allow-untrained
python toolkit.py export-onnx runs/joint01/candidate.pt artifacts/joint01.onnx
python toolkit.py reference-pack runs/joint01/candidate.pt data/team_split.jsonl artifacts/reference01.npz
python toolkit.py run-onnx artifacts/joint01.onnx artifacts/reference01.npz artifacts/onnx_outputs01.npz
python toolkit.py compare-packs artifacts/reference01.npz artifacts/onnx_outputs01.npz --manifest data/team_split.jsonl --report reports/onnx_parity01.json
```

ONNX는 고정 B=1 / opset 12 / FP32 I/O입니다. 네 출력 이름은 계획과 같습니다. ONNX checker와 ONNX Runtime 비교가 export에 포함됩니다. 엔진 내부 FP16 사용 여부와 별도로 실제 binding dtype을 읽습니다. 초기 FP16 비교 허용값은 logits 최대 절대차 0.05 / 좌표 0.005m이며 팀 합의값으로 변경해야 합니다. 수치 비교와 작업별 지표 비악화를 모두 확인합니다. 숫자가 비슷하다는 것만으로 주행 품질을 보장하지 않습니다.

현재 PC 환경에서는 opset 12를 위해 명시적으로 선택한 TorchScript ONNX exporter의 deprecation 경고가 출력됩니다. 변환/실행 검사는 통과했습니다. 향후 PyTorch를 올릴 때는 Nano의 오래된 파서와 export 경로를 함께 다시 검증해야 합니다.

## 5. Nano 배포와 속도 측정

Nano에는 `toolkit.py`, `jetank_ml`, `configs`, ONNX와 같은 이름의 `.json`, reference `.npz`와 같은 이름의 `.json`을 복사합니다. `probe/build-engine/run-engine/camera-benchmark`는 PyTorch를 import하지 않습니다. 원래 Nano의 Python 3.6 문법과 TensorRT 7/8 binding API를 대상으로 작성했습니다. **현재 PC에서 실제 TensorRT/CSI 카메라/모터 실행은 검증하지 못했습니다.**

Nano에 PC용 `requirements-pc.txt`를 설치하지 마세요. JetPack에 맞는 TensorRT, NumPy, PyCUDA 및 GStreamer Python GI/GstVideo, 실차 구동 시 기존 jetbot 패키지를 사용합니다. TensorRT 10/11 API나 Orin 성능을 가정하지 않습니다.

```bash
python3 toolkit.py probe --report reports/nano_environment.json
python3 toolkit.py build-engine artifacts/joint01.onnx artifacts/joint01.engine --workspace-mb 256
python3 toolkit.py run-engine artifacts/joint01.engine artifacts/reference01.npz artifacts/nano_outputs01.npz --repeats 30
```

PC로 `nano_outputs01.npz`와 `.json`을 가져와 동일 입력 비교를 합니다.

```powershell
python toolkit.py compare-packs artifacts/reference01.npz artifacts/nano_outputs01.npz --manifest data/team_split.jsonl --report reports/nano_parity01.json
```

`run-engine`은 GPU 동기화와 H2D/D2H를 포함한 평균/P95/P99이며 카메라·전처리·모터를 포함하지 않습니다. 실제 전체 경로는 Nano에서:

```bash
python3 toolkit.py camera-benchmark artifacts/joint01.engine configs/drive_calibration.template.json runs/nano_camera01 --seconds 300
```

기본값은 **모터를 import/구동하지 않는 dry-run**입니다. 816×616 NV12 → 224×224 BGRx → BGR 전체 시야 파이프라인, appsink 1프레임/drop, GStreamer buffer PTS를 사용합니다. 현재 카메라 프로필과 동일한 센서 모드인지 장비에서 확인해야 합니다. PTS 기준 촬영→판단, 전처리+추론+제어, 프로세스 최대 RSS, 장치/온도 정보를 남깁니다. 센서 PTS의 정확성·ISP 지연 및 물리 모터 반응은 별도로 측정해야 합니다. 긴 실행 중 전력 모드/발열 조건을 함께 기록하세요.

## 6. 통합 제어기와 실제 모터 사용

`replay-control`은 파일 예측만 사용하며 모터에 접근하지 않습니다.

```powershell
python toolkit.py replay-control reports/joint01_predictions.jsonl configs/drive_calibration.template.json reports/control_preview.jsonl
```

제어기는 보이는 전방 목표점을 기준으로 **학습 때 검사한 세 곡률 중 하나만** 고릅니다. 동점이면 직진을 우선합니다. blocked/unknown 후보는 선택하지 않습니다. 경로가 보이지만 횡방향 오차가 크면 복귀 속도를 적용합니다. 도로가 안 보이면 정지하며 자동 좌회전 탐색이나 후진 탐색은 아직 구현 범위에 넣지 않았습니다.

`configs/drive_calibration.template.json`을 복사하여 다음을 실측·검증하고 입력합니다.

- 현재 모델/계약 해시와 카메라 보정 상태, 임계값 검증 상태.
- 촬영부터 모터 명령까지 P99 지연 및 명령 후 물리 반응 시간.
- 속도별 제동 거리: `[m/s, m]`, 시작은 `[0,0]`, 실제 측정 범위를 넘어 외삽하지 않음.
- 좌우 궤도 각각 `[m/s, PWM]`, 유효 궤도 간격. 제자리 회전/슬립에 의해 운동학이 달라지므로 실제 후보 곡선과 일치하는지 확인.
- 신뢰 가능한 관측 거리, 직선/곡선/복귀 속도 상한, 프레임 만료 시간.

속도는 `v × 지연 + 보수적인 실측 제동 거리 + 여유 ≤ 관측 거리`를 만족하는 범위에서 정합니다. 좌우 출력을 따로 잘라 곡률을 바꾸지 않습니다. 설정이 없으면 속도는 0이고 선택 후보만 참고용으로 남깁니다. 단안 모델/미측정 운동학의 불확실성을 없애 주는 보장은 아닙니다.

실제 장비에서 검증된 학습 모델과 해당 모델에 맞는 측정 설정을 준비한 후에만 사용자가 명시적으로 `--drive`를 지정합니다.

```bash
python3 toolkit.py camera-benchmark artifacts/joint01.engine configs/my_measured_drive.json runs/drive01 --seconds 60 --drive
```

모터 쓰기는 하나의 전용 스레드가 담당하며 명령 만료·추론 지연·예외 시 정지합니다. 같은 도구의 중복 프로세스는 파일 잠금으로 막습니다. 다른 주행 노트북을 동시에 실행하지 않습니다. watchdog은 프로세스/OS/I2C 자체가 멎는 상황까지 해결하지 않으므로 실제 주행 검증이 필요합니다. 실제 모터 write까지의 시간도 기록하지만 PWM write와 차체 실제 반응은 다릅니다.

## 검증 재실행

```powershell
python -m pytest tests -q --junitxml=reports/tests.xml
node tests/annotator_ui_smoke.cjs
python smoke_pipeline.py --output-dir runs/pc_workflow_check01
```

테스트는 BN 고정/gradient, 미주석과 unknown의 차이, 가시성 마스크, 잘못된 백본 결합 거부, ONNX 실제 실행, RGB/BGR 일치, 세션·이미지·개체 누수, 보정 좌표 및 제어 후보/정지 규칙을 검사합니다. HTML 테스트는 UI 이벤트와 내보내기 로직을 검사하며 브라우저의 시각적 렌더링 검증과는 별개입니다.

설계 근거: [TorchVision MobileNetV2 소스](https://docs.pytorch.org/vision/main/_modules/torchvision/models/mobilenetv2.html), [공식 가중치 규격](https://docs.pytorch.org/vision/main/models/generated/torchvision.models.mobilenet_v2.html), [NVIDIA TensorRT Python API](https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-825/api/python_api/index.html). 실제 설치된 Nano 버전의 파서/엔진 변환 성공 여부가 최종 호환성 판단 기준입니다.
