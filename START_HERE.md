# PC에서 시작하기

Windows x64, Python 3.12 기준이다. Qt 미리보기와 지도 재생에 같은 가상환경을 사용한다. 초기 확인에는 차량, 브로커, 주행 기록이나 가중치가 필요 없다.

## 1. 처음 한 번만 설치

PowerShell에서 저장소 루트로 이동한다. `python --version`이 3.12인지 확인하고, 여러 버전을 사용한다면 첫 명령에 3.12 실행 파일의 경로를 지정한다.

```powershell
python -I -B scripts/setup_pc.py
```

[설치 도구](scripts/setup_pc.py)는 `.venv-pc`를 새로 만들고 [PC 의존성](requirements/pc.txt)만 설치한다. 패키지 설치 시 인터넷을 사용한다. 내려받은 wheel을 사용할 때는 `--wheels 폴더경로`를 붙인다. 개발 시험용 pytest도 필요하면 첫 설치에 `--test`를 붙인다. 이미 환경이 있으면 아래부터 시작한다. 추가로 새 환경을 만들려면 `--venv .venv-pc-test`와 같은 별도 경로를 사용한다.

## 2. 장치 없이 확인

```powershell
$pc = '.\.venv-pc\Scripts\python.exe'
& $pc -I -B scripts/jetank.py
& $pc -I -B scripts/check_pc.py
& $pc -B -m unittest discover -s tests -v
```

정상이라면 설정 확인, `Korean 800x480 / 1120x672 offscreen`과 단위 시험 `OK`가 출력된다. 첫 명령은 설정 형식만 검사한다. 두 번째는 화면을 표시하지 않고 한글 그리기와 카메라 투영을 검사한다. 마지막 명령은 임시 루프백 서버를 열었다가 닫는다. 모델 다운로드, 실시간 카메라, 모터, MQTT와 Firebase는 시작하지 않는다.

## 3. 통합 데모 실행

설치 후 [demo/start_demo.cmd](demo/start_demo.cmd)를 두 번 클릭한다. PowerShell에서는 아래 한 줄로 실행할 수 있다.

```powershell
.\.venv-pc\Scripts\python.exe -B -m demo
```

첫 실행 때 `demo/sample_data`에 양방향 합성 예제 약 14 MB를 생성한다. 이후 기존 예제를 재사용한다. **재생**을 누르면 전방 영상과 함께 빈 지도에 바닥이 쌓인다. 한 바퀴가 끝나면 보정 전후를 비교한다. **조작 체험**에서는 기존 Qt 패드와 목적지 선택을 시험한다. [데모 안내](demo/)에서 조작 방법과 선택형 Blender 실험을 확인할 수 있다.

기본 데모는 네트워크 서버를 열지 않는다. Blender, 모델 가중치와 실차 장비는 필요 없다.

### 기존 화면을 따로 열기 (선택)

예제 생성 후 기존 도구만 따로 쓰려면 다음 명령을 사용한다. `$pc`는 2단계에서 지정한 PC 가상환경의 실행 파일이다.

```powershell
& $pc -B scripts/jetank.py preview
& $pc -B scripts/jetank.py replay
```

첫 명령은 한글 Qt 미리보기를 연다. 종료 버튼으로 닫은 후 다음 명령을 실행하고 [기록 재생 화면](http://127.0.0.1:8095/recording)에서 재생을 누른다. 서버는 Ctrl+C로 종료한다. [자료 구성과 방향 선택](demo/)에서 두 화면의 차이와 시험 방법을 확인할 수 있다.

## 4. 기존 실험 자료로 화면 보기 (선택)

기존 실차 자료를 가지고 있다면 개인 설정을 처음 만들 때만 아래 복사 명령을 실행한다.

```powershell
Copy-Item configs/pc.example.json configs/pc.local.json
```

`configs/pc.local.json`의 경로는 **JSON 파일이 있는 폴더 기준**이다. 절대 경로도 사용할 수 있다. Windows에서는 슬래시로 경로를 구분하면 편하다. 자료를 저장소 안에 복사할 필요는 없다.

| 보고 싶은 화면 | 설정할 폴더 | 명령 |
|---|---|---|
| Qt 조작 미리보기 | `preview_data`에 `align22bcw-closure.json`이 있는 폴더 | `& $pc -B scripts/jetank.py preview --config configs/pc.local.json` |
| 기록 재생 | `recordings`에 `index.json`과 관련 세션이 있는 인계 폴더 | `& $pc -B scripts/jetank.py replay --config configs/pc.local.json` |

Qt 조작은 모의 동작이다. 녹화 영상은 같은 폴더의 기존 양방향 `.clips` 자료를 사용한다. 미리보기 지도는 `.local/preview/maps/`에 저장한다. 종료 버튼으로 창을 닫는다.

재생 서버의 기본 주소는 [기록 재생 화면](http://127.0.0.1:8095/recording)이다. `port`를 변경했으면 주소에도 반영한다. 로컬 Three.js 모듈이 있으면 `three_dir`에 `three.module.js`와 `three.core.js`를 담은 폴더를 지정한다. 서버 터미널에서 Ctrl+C로 종료한다.

[장치·학습 환경과 외부 자료](ENVIRONMENT.md)에서 나머지 실행 조건을 확인할 수 있다.

## 5. PC 통합 시험과 CI

[검증 스크립트](scripts/verify_pc.py)는 Windows x64의 Python 3.12를 사용한다. 개발 환경과 분리하려면 저장소 루트의 PowerShell에서 아래 두 줄을 실행한다. 새 가상환경을 만들 때만 첫 줄이 필요하다. 기본 데모에 쓰는 환경과 경로가 다르다.

```powershell
python -I -B scripts/setup_pc.py --test --venv .venv-pc-test
.\.venv-pc-test\Scripts\python.exe -I -B scripts/verify_pc.py
```

[Windows 자동 시험](.github/workflows/pc.yml)은 같은 명령을 세 작업으로 나누어 실행한다. 원하는 시험만 확인하려면 둘째 줄 끝에 `--suite core`, `--suite storage` 또는 `--suite track`을 붙인다.

| 선택 | 확인하는 범위 |
|---|---|
| `core` | 한글 Qt 오프스크린, 합성 주행, 상태 전환과 명령 만료, 통신 복구, 목적지와 경로, 카메라 투영과 지도 보정, 모터 대역, PC 트윈과 조작 화면의 연동 |
| `storage` | 임시 SQLite DB에서 작업 재시작, 중복·누락·재전송, 용량 제한, 업로드 대역과 복구 |
| `track` | 가상 트랙의 도로·차량 모델, 조향, 정차, 본선 복귀 로직 |

`core`는 `demo/sample_data`가 없을 때 합성 자료를 생성한다. 기존 경로의 내용이 예제와 맞지 않으면 설치 안내에 따라 별도의 깨끗한 복제본을 사용한다. 원본 주행 로그와 장치 설정은 불러오지 않는다. 실차와 클라우드 대신 모의 장치와 루프백 연결을 사용한다.

`TEMP`와 `TMP`에는 로컬 디스크의 Windows 기본 임시 폴더를 권장한다. SQLite 기록이 느리면 이전 작업의 종료 기록을 확인하기까지 시간이 걸린다. `test_two_runs_contention_focus_and_disconnect`가 `END_RUN` 이후 실패했다면 같은 시험에서 출력 0 확인 여부와 전송 대기 건수, 임시 디스크 쓰기 지연을 확인한다. 제어와 저장의 시간 제한은 유지한다.

PyTorch가 필요한 충돌 모델 시험은 별도 [모델 환경](models/README.md)에서 진행한다. 원본 기록, 기기 라이브러리, 별도 내보내기 파일, 과거 승인본, 브라우저 환경이 필요한 선택 시험은 준비되지 않은 경우 사유와 함께 건너뛴다. Git에는 합성 화면 GIF 한 개만 포함하며 개인 사진, 발표 파일과 실행한 노트북은 기본 제외한다.
