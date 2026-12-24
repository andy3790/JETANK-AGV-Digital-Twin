# JETANK AGV Digital Twin

전방 어안 카메라 한 대로 검은 선을 따라가는 궤도형 무인운반차(AGV)입니다. 차량이 직접 조향하고, Raspberry Pi 5는 차량에서 받은 영상으로 바닥과 색상 표식을 **2.5D 지도**에 쌓습니다. Qt 화면에서 작업 구역을 선택하면 차량의 방향과 회전 시간을 고려해 경로를 제안합니다.

[English](README.en.md) · [PC 설치](START_HERE.md) · [시스템 구성](docs/system.md) · [실험 결과와 한계](docs/results.md) · [시연 순서](docs/presentation.md)

**Windows에서 바로 체험하기**　x64 Python 3.12를 준비하고 저장소 루트의 PowerShell에서 실행합니다. 첫 줄은 최초 설치 때만 필요합니다.

```powershell
python -I -B scripts/setup_pc.py
.\.venv-pc\Scripts\python.exe -B -m demo
```

[Windows 실행 파일](demo/start_demo.cmd)로 다시 열 수 있습니다. 첫 실행 때 약 14 MB의 합성 자료를 만듭니다. 기본 체험은 모델 가중치, 차량, 서버, Blender 없이 동작합니다.

![합성 전방 영상 한 바퀴를 재생하면서 빈 지도에 도로와 여섯 작업 구역이 나타나는 Qt 화면](docs/media/lap.gif)

*PC 합성 기록의 반시계 주행입니다. 전방 영상에서 관측한 바닥만 나타납니다. 파란 화살표는 추정 위치와 방향, 민트색 선은 이동 경로입니다.*

## 주행에서 지도까지

**AGV**가 전방 영상에서 도로와 조향값을 추정해 좌우 궤도를 제어합니다. **RPi 5**는 MQTT로 작업과 상태를 주고받고, 별도 TCP 연결로 JPEG 영상을 받습니다. 바닥을 평면으로 가정해 영상의 위치를 지면에 옮기고, 연속 영상에서 추정한 이동량에 맞춰 관측을 누적합니다.

| 해 볼 일 | 어디서 확인하나요? |
|---|---|
| 한 바퀴 재생 | **재생**을 누르고 방향과 배속을 고릅니다. 완주 후 보정 전후 지도를 전환합니다. |
| 목적지 주행 체험 | **조작 체험**에서 구역을 고르고 **경로 승인**과 **주행 시작**을 차례로 누릅니다. 모의 차체 위치에 가까운 합성 화면을 보여 줍니다. |
| 실차 결과 확인 | [주행 시험](agv_system/phase12/FIELD25.md)에서 제자리 회전 후 본선 복귀와 주행 중 목적지 변경을 각각 한 번 확인했습니다. |

**RPi 5 시안 2**는 수동 조작과 기본 도로 주행을 지원하며 작업 구역 경로는 미리보기까지 제공합니다. 녹색과 파랑 정차는 별도 현장용 Qt에서 시험했습니다. 반복 정차 정밀도와 불안정한 무선망에서의 연속 수동 조작은 추가 시험이 필요합니다. 충돌 헤드는 위험을 관찰하는 단계입니다.

## 기능별 문서

| 주제 | 문서 |
|---|---|
| PC 재생과 Qt | [통합 데모 및 Blender 실험](demo/README.md) · [실제 장치의 Qt](agv_system/panel/README.md) |
| 장치와 통신 | [환경별 설치와 설정](ENVIRONMENT.md) · [명령과 영상 흐름](docs/system.md) · [SQLite와 동기화](agv_system/storage/README.md) |
| 도로추종과 충돌 판단 | [R12와 Passage V6 모델](models/README.md) · [모델 학습과 내보내기](mobilenetv2_tools/docs/CLI_REFERENCE.md) |
| 위치와 지도 | [기록 위치 추정](virtual_track/reconstruction/pose/README.md) · [실차 바닥 정합과 회전각 비교](agv_system/phase12/ALIGNMENT.md) |
| 학습과 시뮬레이션 | [기초 학습](baseline_training/) · [모델 결합 도구](team_tools/) · [가상 트랙](virtual_track/) |
| 설치와 구성 | [설정 예제](configs/) · [설치 목록](requirements/) · [실행 도구](scripts/) · [PC 통합 시험](START_HERE.md#5-pc-통합-시험과-ci) |
| 근거와 출처 | [실험표](docs/results.md) · [역할별 기여와 자료 사용 범위](docs/credits.md) |

원본 주행 영상, 실차 로그, 모델 파일, 장치 설정은 별도로 관리합니다.

## 저작권 및 사용 범위

이 프로젝트는 교육과 포트폴리오를 위해 만든 작업입니다. **저장소 전체에 적용하는 기본 라이선스는 없습니다.** 저작권은 각 권리자에게 있습니다.

- [Blender 연동 파일 37개](docs/blender-licensing.md)는 [GNU GPL 제3판 또는 그 이후 판](LICENSES/GPL-3.0-or-later.txt)으로 제공합니다. 해당 파일은 GPL 조건에 따라 수정하고 재배포할 수 있습니다.
- 별도 허가가 없는 코드와 문서의 복제·수정·재배포·상업적 이용은 관련 법령과 [GitHub 이용약관](https://docs.github.com/en/site-policy/github-terms/github-terms-of-service)이 허용하는 범위를 넘어설 경우 해당 권리자의 사전 허가가 필요합니다.
- 외부 라이브러리, 모델, 데이터에는 각 권리자의 조건이 적용됩니다. [기여 및 자료별 제공 범위](docs/credits.md)를 확인하세요.
