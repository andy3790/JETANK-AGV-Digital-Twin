# 도로추종과 통과 가능성 모델

[PC 합성 예제](../demo/)는 아래 모델 없이 동작한다. 이 문서는 기존 자산을 보유한 사람이 출력이 유지되는지 확인할 때 사용한다. [manifest.json](manifest.json)에 입출력 순서, 크기와 파일 목록을 기록했다.

## 같은 영상을 처리하는 네 가지 구성

| 구분 | 입력 | 출력과 쓰임 |
|---|---|---|
| R12 도로추종 | `image` | `route_logits`와 `steering`을 [주행 제어기](../agv_system/edge/rejoin.py)가 해석한다. 조향값만으로 좌우 모터 출력이 정해지지 않는다. |
| Passage V6 | `image`와 `motions` | 각 후보의 `collision_logits`를 낸다. epoch 26의 헤드와 공통 백본이 모두 필요하다. |
| 6A 결합 | `image`와 `motions` | 두 모델이 앞부분 14개 블록과 그 통계를 공유한다. 분기 이후 도로 출력 두 개와 충돌 출력을 독립 모델들과 비교한다. |
| Phase 11 관찰 시험 | `image`를 `visual.onnx`에 입력 | 도로 출력 두 개와 `visual` 특징을 얻는다. `scorer.npz`의 계수와 동작 후보로 위험을 별도 계산한다. 이 시험에서 판정은 모터에 전달되지 않는다. |

- **입력 영상**은 어안 왜곡을 유지한 224×224 BGR uint8이다. RGB로 바꾸고 255로 나눈 뒤 채널별 평균 `[0.485, 0.456, 0.406]`을 빼고 표준편차 `[0.229, 0.224, 0.225]`로 나눈다. 결과는 float32 `[1,3,224,224]`이다. 지도용 지면 투영이나 추가 리사이즈를 적용하지 않는다.
- **도로 출력**은 float32 `[1,3,56,56]`과 `[1,1]`이다. Phase 11이 분리한 시각 특징은 `[1,128]`이다.
- **동작 후보**는 float32 `[1,16,5]`이다. 한 행에 후보 속도(m/s), 후보 각속도(rad/s), 예측 시간(s), 현재 속도(m/s), 현재 각속도(rad/s)를 이 순서로 넣는다. PWM 값을 넣거나 밖에서 정규화를 반복하지 않는다. 후보 순서와 배율은 [동작 규격](../mobilenetv2_tools/configs/contract_motion_v6.json)을 따른다.
- **통과 판정**은 float32 `[1,16,3]`의 원시 점수에서 구한다. 통과·차단·불확실 세 상태를 구분한다. 출력 일치 시험으로 실제 장애물 탐지율, 제동 거리 또는 회피 가능성을 판단할 수 없다.

## R12만 확인하기

Windows x64 Python 3.12에서 저장소 루트를 기준으로 실행한다. 예시의 `..\assets`는 본인이 확보한 외부 자료 폴더로 바꾼다. 실행에 필요한 파일은 해당 `runtime` 안의 `road.onnx`, `drive.json`, `reference.npz` 세 개다.

```powershell
$assets = '..\assets'
$runtime = Join-Path $assets 'pjt8_road_head\JETANK_Log_Handoff_2026-11-27\versions\12_rejoin_priority\runtime'
python -m venv .venv-r12
$r12 = '.\.venv-r12\Scripts\python.exe'
& $r12 -m pip install -r requirements/r12-check.txt
& $r12 -B scripts/check_models.py --runtime $runtime
```

검사기는 참조 영상 3장의 형태·자료형과 유한한 값을 확인한다. `r12`의 `max_abs_route`와 `max_abs_steering`은 참조 출력과의 최대 절대 차이다.

## V6 결합과 분리 시험

`$assets` 아래에 다음 구조로 원본을 준비한다. [기준 모델 정보](../team_tools/reference/release.json)와 동작 규격은 저장소에 포함한다. 같은 파일명의 이전 헤드는 사용할 수 없다. ZIP은 전달받은 상태로 둔다.

```text
pjt8_road_head/JETANK_Log_Handoff_2026-11-27/
  versions/12_rejoin_priority/runtime/
    road.onnx
    drive.json
    reference.npz
  models/track_follow/
    auto_candidate.json
    road_following_auto.pt
deliverables/JETANK_Collision_Passage_V6/collision_head.zip
jetank_road/team_tools/reference/shared_backbone_v6.pt
```

기존 학습용 PyTorch CUDA 12.8 빌드를 사용하는 별도 환경이다. 설치 용량이 크다. 아래 검증은 CPU에서 수행하며, 새 ONNX와 분리 결과는 임시 폴더에서만 만든다.

```powershell
python -m venv .venv-model
$ml = '.\.venv-model\Scripts\python.exe'
& $ml -m pip install -r requirements/model-check.txt
& $ml -B scripts/check_models.py --root $assets
```

보관한 출력도 확인하려면 `--graphs`에 `combined.onnx`와 `collision.onnx`가 있는 폴더를, `--shadow`에 `visual.onnx`, `scorer.npz`, `expected.npz`가 있는 폴더를 지정한다.

```powershell
& $ml -B scripts/check_models.py --root $assets --graphs ..\exports\6A --shadow ..\exports\phase11
```

참조 영상 3장에 속도·각속도 쌍 `(0,0)`, `(0.08,0.6)`, `(0.16,-0.4)`를 하나씩 대응시킨다. 각 16개 후보를 비교한다. 정상 결과는 종료 코드 0, `parity=true`, `state_disagreements=[0,48]`이다. 판정 차이가 없어도 도로·충돌 점수와 분리한 특징으로 계산한 출력이 허용 오차를 넘으면 실패한다. [검사기](../scripts/check_models.py)와 [6A 비교 기준](../agv_system/collision/evaluate.py)에서 세부 기준을 볼 수 있다.

## 배포 범위

가중치·모델 내보내기 결과·실차 참조 프레임과 원본 주행 기록은 재배포 허용 근거가 확인될 때까지 별도 보관한다. 현재 Release 후보는 없다. TensorRT 엔진은 기기 환경에 종속되므로 제외한다. 검사기는 모델을 다운로드하지 않으며 장치 시험과 실차 배포 판단을 수행하지 않는다.
