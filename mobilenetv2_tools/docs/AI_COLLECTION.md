# AI 데이터 수집 절차

AI는 수집 계획을 조정하고 `workflow.py`를 실행한 뒤 라벨 분포·검증 결과를 검토합니다. 기존 `virtual_track`의 Cycles·OpenCV fisheye·화질 후처리·가시성 기반 라벨 변환을 사용합니다. 상대 경로는 모두 `mobilenetv2_tools` 기준입니다.

프로젝트 루트의 `Collect Labeled Data.cmd`가 이 전체 절차를 실행합니다. 사진마다 정답을 입력할 필요가 없습니다. 기본 24장이고, `Collect Labeled Data.ps1 -Count 80 -Seed 20261116`으로 수량·seed를 바꿀 수 있습니다. 자동 실행/터미널에서는 `-NoOpen`으로 결과 브라우저 열기를 생략합니다. 기본 카메라와 차체·후보 이동 경로는 유지하며, 충돌 상태는 시뮬레이터의 실제 기하 판정으로 정합니다.

수집·변환은 `configs/contract_motion_v6.json`을 기본으로 사용합니다. 화면의 y=200.5/140.5/80.5px 행에서 같은 도로 중심선의 x 좌표와 가시성을 만듭니다. 양방향 경로이며 가려진 점은 제외합니다. RGB 전처리를 유지하며, 차체 통과는 clear, 실제 충돌 원인이 3픽셀 이상 보이는 경우는 blocked, 보이지 않는 충돌은 방향별 학습 제외입니다. 여유폭은 별도로 표시합니다. 기존 미터 규격으로 재현하려면 `workflow.py --contract configs/contract_bidirectional_v2.json prepare ...`처럼 지정하세요. `audit`과 노트북의 `CONTRACT="auto"`는 데이터 규격을 읽습니다. 픽셀 규칙은 [PIXEL_WAYPOINTS.md](PIXEL_WAYPOINTS.md), 16개 동작과 5개 합성 자기 속도 조건은 [ACTION_MOTION.md](ACTION_MOTION.md)를 참고하세요. 사진 한 장의 조건들은 같은 분할에 유지됩니다.

## 1. 계획 검사

```powershell
& ..\.venv\Scripts\python.exe workflow.py plan --plan workflows/collect_pilot.json --count 24 --seed 20261116
```

| 항목 | 뜻 |
|---|---|
| `purpose` | `pilot`: 소량 수집·검사, `training`: 본 수집 전 시야 조건 검사 |
| `simulator_config` | 복사해서 사용할 시뮬레이터 설정 JSON |
| `route_id` | 모델 규격과 일치해야 함. 현재 `outer` |
| `scenarios` | 지원 상황들의 중복 없는 목록 |
| `count` | 상황 수의 배수, 최소 3개 완전한 배치 |
| `seed` | 재현용 난수 seed |
| `timeout_minutes` | Blender 프로세스 시간 제한 |

기본 24장은 도구 확인과 라벨 검토용입니다. v6에서는 카메라 관측률 상한을 참고 정보로 보고합니다. 이 값을 이유로 clear 정답이나 수집을 차단하지 않습니다.

메모리에서 복사한 설정의 경로 선택·상황 목록·임시 분할 순서만 조정합니다. 렌더 품질, 어안 모델, 노이즈·색감·JPEG 설정은 유지합니다.

## 2. 촬영부터 데이터 검사까지

시뮬레이터 소스 수정이 끝난 상태에서 실행합니다. 별도 백그라운드 Blender가 같은 PC의 CPU/GPU를 사용하므로 동시 렌더링은 피하는 편이 좋습니다.

```powershell
& ..\.venv\Scripts\python.exe workflow.py collect --plan workflows/collect_pilot.json --count 24 --seed 20261116
```

자동 실행 순서:

1. 카메라·모델 규격, 배치 수 검사 및 바닥 관측률 참고 통계.
2. 실행별 설정 복사 및 시뮬레이터 source hash 기록.
3. Blender RGB·semantic mask·range depth·장면 상태 수집.
4. 완료 상태와 이미지 수 확인. 실패·시간 초과 데이터는 학습 manifest로 등록하지 않음.
5. 실제 차체 통과=clear / 보이는 원인과 실제 충돌=blocked / 비가시 충돌 또는 수치적 미확정=학습 제외, 픽셀 좌표 3개 목표점과 가시성 라벨 생성.
6. 세션·장애물 개체를 묶어 train/val/test 분할, 이미지 해시·분할 누수 검사.
7. `readiness.json`과 자동 라벨 확인 화면 `prepared/index.html` 생성.
8. `data/latest_collection.json`에 프로젝트 내부 상대 경로로 등록. 노트북 `MANIFEST="latest"`가 이 데이터셋을 선택함.

확인 화면은 실제 학습 라벨을 보여 줍니다. 충돌 라벨은 차체 전체의 유한 후보 이동을 검사합니다. 2.5cm 안전 여유폭은 별도 진단입니다. 확인 화면의 빨간 테두리는 실제 충돌 원인 물체의 보이는 부분이며, 위에서 본 장면에서 차체·카메라·선택 경로를 비교할 수 있습니다. 바닥 관측률은 참고 정보입니다. 도로 목표점은 기존처럼 보이는 좌표만 학습합니다. 장면의 위치·장애물·충돌 정답은 모델 입력이나 실행 시 조향 선택에 전달하지 않습니다.

진행 상황은 `runs/collection_.../blender.log`에 남습니다. `status.json`의 complete는 수집 완료를 뜻하며, 학습 조건은 별도의 `training_allowed`와 `blockers`로 확인합니다. 도로 단독 학습은 `road_training_allowed`와 노트북 `MODE="road"`를 사용합니다. CLI 종료 코드도 명령 실행 성공 여부를 뜻합니다.

시간 초과·중단은 이번 명령이 실행한 Blender 프로세스만 종료합니다. 실패한 실행 폴더는 조사할 수 있게 남깁니다. 재실행에는 새 폴더를 사용합니다.

## 3. 결과에 따른 다음 작업

- `clear` 없음: 실제 후보 경로들이 모두 충돌하는지 장면 배치·차체·후보 경로 정의를 확인.
- 특정 상황 부족: 지원 상황 목록을 조정한 새 계획 사용.
- 장애물별 검증 오류: 해당 사례를 train에 보강하고, test는 모델 선택에 사용하지 않음.
- 길 이탈·검은 물체 문제: 이탈·방향 오류·lost·black_distractor의 이미지와 라벨을 함께 검토.
- 합성 데이터만 있음: 실사진 주석 도구와 상세 CLI로 실데이터 보강.

기본 수집은 실행당 별도 데이터셋을 만듭니다. 여러 결과를 통합하려면 기존 `toolkit.py split`을 사용하세요. 이미 평가에 사용한 분할을 섞지 않도록 별도의 새 실험 데이터 버전으로 관리해야 합니다. 노트북 `MANIFEST`에 통합 manifest 경로를 지정할 수 있습니다.

## AI에게 요청하는 예

> collect_pilot 계획을 먼저 검사하고, 실제 충돌 정답이 어떤 후보 이동을 의미하는지 설명해줘. 소량 pilot 수집 후 이미지 예시·라벨 분포·세션 분할을 확인해줘. 학습 manifest 경로와 부족한 항목을 알려줘. 큰 수집은 결과를 검토한 후 진행하고, 기존 카메라 규격과 관측 기준을 임의로 낮추지 마.

노트북의 `MANIFEST="latest"`가 최신 결과를 읽습니다. 기존 32장으로 연습하려면 `MANIFEST="data/photo_v2_outer_split.jsonl"`을 명시하세요.
