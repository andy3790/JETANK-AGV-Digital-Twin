# 기여와 자료 출처

[프로젝트](../README.md) · [모델 준비](../models/README.md) · [환경과 외부 입력](../ENVIRONMENT.md)

## 역할별 기여

팀 인계 문서와 개발 기록에 확인된 역할로 구분했다. 한 사람이 여러 역할에 참여할 수 있다. 표의 행 수는 인원수와 무관하며, 독립 저장소의 커밋 작성자는 원래 기여자를 대표하지 않는다.

| 역할 | 기여 범위 | 관련 구현 |
|---|---|---|
| 도로추종 모델 | 도로 학습 자료, 도로 헤드, 조향 및 본선 복귀 | [학습 도구](../mobilenetv2_tools/) · [R12 실행](../agv_system/edge/rejoin.py) |
| 충돌 판단 모델 | 공통 백본 규격에 맞춘 Passage V6 헤드 학습과 인계 | [모델 결합](../agv_system/collision/model.py) · [동작 후보 규격](../mobilenetv2_tools/configs/contract_motion_v6.json) |
| RPi 운영 환경과 초기 화면 | Qt GUI 이식, 로컬 Qwen 환경과 Firebase 기본 연동 | [통합 Qt 화면](../agv_system/panel/README.md) · [동기화](../agv_system/storage/README.md) |
| 차량과 제어 시스템 통합 | MQTT 연동, 수동·자동 전환, 명령 만료 처리, 도로 주행과 현장 시험 | [제어](../agv_system/control/) · [통신](../agv_system/transport/) · [현장 기록](../agv_system/phase12/FIELD25.md) |
| 시뮬레이션과 지도 | Blender 가상 코스, 영상 재생과 위치 추정, 지면 누적·정합 검증, PC 체험 | [가상 트랙](../virtual_track/) · [지도](../agv_system/phase12/) · [데모](../demo/) |

도로추종 계열의 학습·시뮬레이션 도구, 장치 통합 계열의 `agv_system`, 별도 시뮬레이터 계열의 `virtual_track/reconstruction`을 새 이력에 모았다. 원본 커밋과 통합 경로의 대조표는 팀 내부에서 관리한다.

## 자료별 사용 범위

| 자료 | 저장소에서 제공하는 내용 | 별도 준비 또는 확인할 내용 |
|---|---|---|
| PC 예제와 화면 | [합성 생성기](../demo/generate.py)와 [한 바퀴 GIF](media/lap.gif). Qt의 합성 반시계 재생을 캡처했다. | 원본 영상이 들어 있지 않다. 실행할 때 로컬에서 합성 자료를 만든다. |
| 실차 관측과 평가 | 시험 조건과 결과 요약, [정합 분석 코드](../agv_system/phase12/alignment_audit.py) | 상단 촬영물, 전방 실차 프레임, 전체 로그와 식별 정보는 별도 관리한다. |
| R12, Passage V6, 6A와 Phase 11 | [입출력 명세](../models/manifest.json)와 [대조 코드](../scripts/check_models.py) | 원본 체크포인트, 공통 백본, 참조 영상, ONNX, 기기별 엔진은 포함하지 않는다. |
| Blender와 외부 학습 자료 | 가상 코스 코드와 형상 설정 | 사진에서 만든 원본 재질과 전체 데이터셋은 별도 관리한다. 기본 비교는 프로그램이 생성한 재질을 쓴다. |
| 로컬 Qwen과 Firestore | 실행 코드와 [설정 예제](../configs/) | 모델 파일, 클라우드 계정과 서비스 키는 제공하지 않는다. |
| 외부 패키지 | [설치 목록](../requirements/) | 런타임과 의존성은 각 배포처의 조건을 확인한다. |

## 저작권 및 사용 범위

기여는 역할별로 표기하며 저작권은 각 권리자에게 있습니다. 저장소 전체에 적용하는 기본 라이선스는 없습니다. [Blender 연동 파일 목록](blender-licensing.md)에 열거한 파일에는 [GNU GPL 제3판 또는 그 이후 판](../LICENSES/GPL-3.0-or-later.txt)을 적용합니다.

그 밖의 코드와 문서는 [README의 저작권 및 사용 범위](../README.md#저작권-및-사용-범위)를 따릅니다. 별도로 관리하는 모델·촬영물·학습 자료의 재배포 권한은 이 저장소에 포함되지 않습니다.
