# 실행 환경과 설정

[PC 시작 안내](START_HERE.md) · [기본 검사](scripts/check_pc.py) · [실행 도구](scripts/jetank.py)

## 환경 선택

| 역할 | 실행 기준 | 의존성과 경계 |
|---|---|---|
| Windows PC | x64 Python 3.12, `.venv-pc` | [기본](requirements/pc.txt) 또는 [시험 포함](requirements/pc-test.txt). Qt와 지도 재생을 함께 사용한다. |
| RPi 5 | 64비트 Raspberry Pi OS, Python 3.13 | [Qt·영상·클라이언트](requirements/rpi.txt). OS에서 Mosquitto와 libmosquitto 2.x, 데스크톱과 한글 글꼴이 필요하다. |
| Jetson Nano | 기존 JetPack 컨테이너의 Python 3.6.9 | [호환 패키지 목록](requirements/jetson.txt). TensorRT·CUDA·GStreamer·OpenCV·NumPy는 장치 런타임을 유지한다. |
| 학습 | 별도 Windows CUDA 환경 | [기존 CUDA 12.8 잠금 파일 연결](requirements/train-cu128.txt). 원래의 `Setup Training.ps1`은 학습 전용 `.venv`를 사용한다. |
| Blender | Blender 내장 Python | [실행기](virtual_track/launch.py)는 `PJT8_BLENDER` 또는 PATH를 사용한다. Blender가 제공하는 NumPy와 OpenImageIO를 이용한다. |

PC의 Python 3.12.14, NumPy 1.26.4, OpenCV Headless 4.10.0.84, PySide6 Essentials 6.8.3 조합을 새 가상환경에서 확인했다. 장치별 목록은 기존 설치 이력과 소스 의존성을 기준으로 작성했다. 이 버전에서 RPi 및 Jetson에 새로 설치하거나 실제 모터로 시험하지 않았다.

## 설정 파일 사용법

[PC](configs/pc.example.json), [RPi](configs/rpi.example.json), [Jetson](configs/jetson.example.json) 중 해당 예제를 같은 폴더의 `*.local.json`으로 복사한다. 세 예제만 버전 관리한다. 실제 계정·비밀번호·키는 입력 항목이 아니다. 서비스 계정 파일은 저장소 밖에 둔다.

```text
python scripts/jetank.py check --config configs/pc.local.json
```

- 인자가 없으면 PC 예제의 형식만 검사한다. `check`는 장치 접속, 모델 불러오기, 파일 존재 확인을 수행하지 않는다. 실제 실행 시 해당 명령의 필수 입력을 추가로 확인한다.
- 경로는 설정 파일 기준이다. `~`는 실행 계정의 홈이다. `container_root`만 Linux 컨테이너 내부의 절대 경로다. 주소는 IPv4, 포트는 1~65535 범위 정수다. 빈 장치 주소는 설정 예시용이며 시작할 때 거절된다.
- `preview`, `replay`는 오프라인 PC 명령이다. `panel`, `edge`는 해당 Linux 장치에 배포한 뒤 명시적으로 시작하는 모터 대역용이다. 설정으로 실차 세션을 만들 수 없다. `JETANK_FIELD_SESSION`이 남아 있으면 대역 실행을 거절한다.
- 패키지만 별도로 배포할 때는 `scripts/jetank.py`와 `configs/`도 같은 상위 경로 아래에 유지한다. 설정값은 자식 프로세스에 전달된다. 셸 프로필과 전역 환경은 수정하지 않는다.

## RPi 5

빈 위치에서 `python3.13 -m venv .venv-pi`로 가상환경을 만들고 `.venv-pi/bin/python -m pip install -r requirements/rpi.txt`로 패널 의존성을 설치한다. ARM용 배포 파일과 운영체제 라이브러리 호환성은 대상 장치에서 확인한다. 기존 팀원 환경은 그대로 둔다. [패키징 도구](agv_system/panel/stage.py)로 PC에서 `python -m agv_system.panel.stage .local/stage`를 실행하면 `panel9b`가 생성된다. 장치의 `controller_root` 아래에 이 폴더가 필요하다.

| 설정 | 의미 |
|---|---|
| `controller_root`, `python` | 배포 폴더의 상위 경로와 패널 가상환경 실행 파일 |
| `broker`, `broker_port` | RPi의 브로커 접속 주소와 포트. 기본 루프백, 1883 |
| `agv_ip`, `video_port` | Jetson 영상 수신 대상. 기본 포트 8089 |
| `panel_port` | Qt와 로컬 제어 서비스가 공유하는 포트. 기본 8074 |
| `store` | SQLite 저장 폴더의 상위 경로. 실제 RPi 대기열은 그 아래 `rpi/`에 있다. |
| `firebase`, `firebase_key` | 기본 `false`. 명시적으로 켜고 외부 서비스 계정 파일 경로를 지정해야 한다. |
| `qwen_gguf` | 보유한 로컬 GGUF 경로. 생략 시 패널 폴더에 이미 있는 변환본을 사용할 수 있다. |

장치에서 `python3 scripts/jetank.py panel --config configs/rpi.local.json`을 실행하면 MQTT와 영상 수신을 시작한다. 기존 실행기에서 직접 바꿀 수 있는 환경 변수는 `JETANK_CONTROLLER_ROOT`, `JETANK_PANEL_PYTHON`, `JETANK_STORE`, `JETANK_BROKER`, `JETANK_BROKER_PORT`, `JETANK_VIDEO_PORT`, `JETANK_PORT`다. 현장 설치본에 별도 OpenCV 폴더가 필요하면 직접 실행 시 `JETANK_CV_DIR`을 지정할 수 있다.

**선택 기능**

- [Firebase](requirements/rpi-firebase.txt)는 `firebase-admin`으로 `jetank_agv_history_v1`에 기록한다. 팀원 GUI의 업로더나 명령 테이블을 호출하지 않는다. 동기화를 켜면 선택한 SQLite에 남은 이전 기록도 전송될 수 있다. 직접 실행 시 `JETANK_FIRESTORE=1`과 `JETANK_FIREBASE_KEY`가 필요하다.
- [Qwen](requirements/rpi-qwen.txt)은 질문을 받을 때 별도 프로세스에서 `llama_cpp`와 로컬 GGUF를 사용한다. 직접 실행 시 `LLAMA_MODEL_PATH`로 지정한다. 미지정 시 `phase12deploy/Qwen3-0.6B-Q4_K_M.gguf`를 찾는다. 모델 자동 다운로드나 Ollama 호출은 없다.

## Jetson Nano

기존 확인 기준은 L4T 32.5.0, TensorRT 7.1.3, NumPy 1.19.4, OpenCV 4.1.1이다. Python 3.6의 `dataclasses`와 `typing_extensions`도 필요하다. 변환된 코드를 PC에서 따로 불러오는 시험에도 해당 PC 버전과 호환되는 `typing_extensions`가 필요하다. 장치에 PC용 의존성 전체를 설치하지 않는다.

1. PC에서 외부 R12 인계 폴더의 `runtime`과 같은 버전의 세션을 준비한다. [Jetson 생성기](agv_system/jetson/bundle.py)는 타입 표기를 변환하고 카메라·추론 구성 요소와 검증 입력을 묶는다. `python -m agv_system.jetson.bundle RUNTIME .local/stage/jetson9d`에서 `RUNTIME`은 실제 경로로 바꾼다. 출력 폴더는 새 경로여야 한다.
2. 대역 브리지를 만들려면 `.local/stage/paho-mqtt-1.6.1.tar.gz` 원본이 필요하다. `python -m agv_system.panel.stage .local/stage --runtime RUNTIME`을 실행해 `edge9b`를 만든다. 두 출력 폴더를 호스트의 `agv_root` 아래에 두고 같은 내용이 컨테이너의 `container_root`에 마운트되는지 확인한다. 예제의 마운트와 `container` 이름은 실제 환경에 맞춘다.
3. 대상 컨테이너의 `jetson9d`에서 `python3 -B -m agv_system.jetson check`를 실행하면 엔진이 없을 때 로컬 ONNX에서 생성하고 기준 입력을 검사한다. `replay`는 기록과 모터 대역을 사용한다. `camera`는 실제 카메라를 사용한다. 생성 엔진은 배포 파일에서 제외한다.
4. `broker`에는 RPi의 Jetson 쪽 IPv4를 지정한다. 현재 브리지는 그 주소를 영상 수신자로도 허용한다. 양쪽 `broker_port`와 `video_port`를 각각 맞춘다. `python3 scripts/jetank.py edge --config configs/jetson.local.json`은 실제 카메라, MQTT와 모터 대역을 시작한다. 실차 드라이버를 포함하지 않는다.

호스트 셸에서 직접 실행·상태 확인·종료할 때는 `JETANK_CONTAINER_ROOT`를 실제 마운트로 지정한다. `JETANK_AGV_ROOT`와 `JETANK_CONTAINER`는 호스트 경로와 컨테이너 이름, `JETANK_BROKER_PORT`와 `JETANK_VIDEO_PORT`는 공통 포트다. 상태 확인과 종료에는 `edge9b/start_edge.sh status`와 `edge9b/start_edge.sh stop`을 해당 셸에서 사용한다. 별도 [현장 실행 절차](agv_system/panel/README.md)는 현장 확인, 세션 일치, 장치 점유 확인, 모터 잠금과 정지 응답 검사를 유지한다.

## 추가 자료와 시험

기본 확인 절차는 [시작 안내](START_HERE.md)에 있다. [통합 데모와 합성 자료 생성](demo/)에는 PC 환경만 사용한다. 통합 데모의 자료 경로는 `--data`로 지정한다. 이전 실험용 `JETANK_*` 환경변수는 해당 자식 프로세스에서만 무시한다. R12 참조 대조와 V6 결합 시험은 [모델별 준비 안내](models/)에 따라 가중치와 독립 환경을 별도로 준비한다.

| 기존 도구의 변수 | 읽어 오는 자료 |
|---|---|
| `JETANK_PREVIEW_DATA` | Qt용 지도와 카메라 기록 |
| `JETANK_HANDOFF` | `index.json`을 포함하는 인계 자료 루트. 과거 주행 평가 도구는 이 색인에서 개발에 사용한 주행을 찾아 제외한다. 일치하는 기록이 없거나 여러 건이면 평가를 중단한다. |
| `JETANK_7C` | 7B·7C 연동용으로 이 저장소 루트 지정 |
| `JETANK_TEST_DATA` | 학습 사진, 분할 명세, 매트 텍스처가 있는 원본 구조 |
| `JETANK_ROOT` | R12·V6 결합 실험 자료가 있는 루트 |
| `JETANK_EVAL_REFERENCE` | 평가용 독립 기준 좌표 CSV |
| `JETANK_REMOTE_ROOT` | 상단 영상 평가 도구가 참조할 원격 호스트 프로젝트 절대 경로 |
| `JETANK_FONT_DIR` | 선택형 한글 글꼴 폴더. Windows에서 별도 지정이 없으면 시스템 글꼴을 사용한다. |

Blender는 `virtual_track/config.json`, 녹화 자료 재구성은 `virtual_track/profiles/reconstruction_field.json`과 `field_drive_v3.json`을 사용한다. 학습·모델 내보내기·실측 비교는 해당 모델 환경에서 검증한다. 자료나 플랫폼이 필요한 시험은 건너뛴 건수를 따로 기록한다.
