# 4B · RPi 로컬 운영 콘솔

RPi의 브라우저에서 작업과 운영권을 관리한다. 페이지, 스타일과 스크립트는 모두 루프백 HTTP 서버가 제공한다. 브라우저는 HTTP로 요청하고 3A 어댑터가 MQTT 발행을 담당한다. 3B의 JPEG 수신과 4A의 SQLite 기록은 별도 작업자가 처리한다.

## 오프라인 대역 실행

저장소 최상위에서 Python 3.11 이상과 기존 NumPy·OpenCV·Pillow 환경을 사용한다. `$art`는 관리 프로그램이 준비한 생성물 경로로 설정한다. Linux에서는 `$art`를 해당 장치의 전용 저장 경로로 바꾼다.

```sh
python -B -m agv_system.console --demo --store "$art/console-demo"
```

RPi 로컬 브라우저에서 `http://127.0.0.1:8074`를 연다. 새 전용 저장 디렉터리에 AGV와 RPi 대역 DB를 만들고, 기존 DB가 있다면 4A의 정상 열기 절차를 사용한다. 합성 영상, 2B의 `DriveService`와 `MotorDouble`, 3A 패킷의 프로세스 내부 전달, 3B의 루프백 JPEG 스트림과 양쪽 4A 저장소로 실행한다.

1. 운영권을 받은 뒤 환경 ID를 입력하고 작업을 연다. 지도 없는 작업은 지도 버전을 공란으로 둔다.
2. 자동을 선택하고 `AUTO_READY`를 확인한 뒤 자동 시작을 누른다. 수동으로 전환할 때는 AGV의 `MANUAL_READY`와 새 영상 표시를 확인한다.
3. 수동에서 **중립 확인**을 누른다. 화면에 **새 누름 대기**가 나타나면 방향 버튼을 새로 누르고 유지한다. 해제 시 0 입력을 보내고 확인 조건을 잃으면 STOP을 요청한다. 모드·세대 교체 뒤에는 다시 중립을 확인한다.
4. STOP은 현재 임무를 취소하고 작업을 유지한다. 작업 종료 후 AGV의 0 출력과 4A의 종료 기록을 대조한다. 신규 작업 가능 표시가 돌아오면 새 작업을 열 수 있다. RPi에 미전송 항목이 있어도 작업 경계가 확인되면 다음 작업을 진행할 수 있다.
5. 잠금 상태에서 RESET하려면 운영권·왕복·0 출력·AGV 자체 점검이 필요하다. 잠금 해제 권한을 가진 화면에서 별도 확인을 선택한다. 대역에서는 확인된 정지 뒤 모의 재점검을 제공한다.

정지 버튼을 누르는 즉시 화면은 **정지 미확인**으로 전환하고 ECHO와 수동 입력, 모드·출발 요청을 멈춘다. 상태 조회와 두 정지 버튼은 계속 사용할 수 있다. 차단 해제에는 새로 접수된 정지 명령 ID와 같은 ID의 AGV `APPLIED`, 현재 연결에서의 해당 세대 0 출력 상태가 모두 필요하다. LOCK STOP에는 영속 잠금 완료도 필요하다. HTTP 응답에 명령 ID를 받지 못했거나 오래된 응답만 남으면 사용자가 새 정지를 요청한다. 확인되지 않은 LOCK STOP은 LOCK STOP으로 다시 요청한다.

정지 요청과 현재 화면의 입력 차단은 브라우저 저장소 오류 중에도 동작한다. 탭 저장과 읽기가 성공한 경우 새로고침 후에도 미확인 정지 의도를 복원한다. 저장소를 사용할 수 없으면 미확인 의도를 현재 페이지의 메모리에만 유지한다. 이 경우 페이지를 유지한 채 같은 종류의 정지를 재요청하여 0 출력과 필요한 잠금 적용을 확인한 뒤 화면을 새로고침하거나 작업을 재개한다. 확인 전에 이미 화면을 닫았거나 새로고침했다면 운영권 획득이나 모드 선택 전에 같은 종류의 정지를 새로 요청하고 확인한다. 정지 확인 뒤 저장 항목 삭제가 실패하면 다음 새로고침에서 이전 의도가 다시 표시될 수 있으므로, 그 화면에서 새 정지 요청으로 확인한다.

## 3A 시험 브로커 및 3B 연결

시연용 실행기는 RPi의 평문 MQTT 브로커(127.0.0.1, 기본 1883)를 사용한다. 인증서 옵션은 필요 없다. 이 설정은 분리된 시연망에서만 쓴다. 아래 명령은 AGV의 MQTT와 영상 송신 서비스가 준비된 뒤 사용한다. 새 RPi 스풀의 첫 실행에만 `--init-store`를 지정한다.

```sh
python -B -m agv_system.console --mqtt --store "$art/console-rpi" --init-store \
  --video "$agv_video_ip:8089"
```

- 로컬 데스크톱 계정이 브라우저 운영 접근의 신뢰 경계다. 서버는 `127.0.0.1`에만 바인딩하며 Host와 쓰기 Origin을 검사한다. 문서별 화면 토큰과 3A의 Seen을 메모리에서 결속한다. 설치 기본 역할에는 운영권 요청과 정지가 포함된다. `--allow-unlock`은 신뢰하는 운영 계정에 잠금 해제 확인을 제공할 경우에만 켠다.
- 기본 자동 시작은 PWM 상한 미설정으로 비활성이다. 승인된 시험 구성에서 서버에 `--max-pwm`을 지정하면 해당 상한으로 `FOLLOW_LINE/STOP`을 요청한다. 최종 수락, 출력 허가와 만료, 정지 API 응답은 AGV에서 판단한다.
- AGV는 3A 상태와 기존 텔레메트리를 사용한다. `telemetry.storage`에는 4A `AGVStore.stats()` 결과를 싣는다. `requested_pwm`과 `returned_pwm`은 각각 좌·우 두 값이며, 미제공이면 null이다. 별도 출력 표본 버전이 있다면 `pwm_state_rev`에 넣는다. AGV에서 신규 작업 접수와 작업 경계 저장을 자체 확인하고, 로그는 3A `log/batch`로 보낸다. RPi는 로컬 커밋된 항목만 3A receipt로 돌려준다. 3A 기본 receipt는 저장 단계 확장 필드를 전달하지 않는다.
- 대역은 2B `Cycle.result.permit`과 이전 출력 반환 시각·외측 PWM을 같은 주기 순서로 사용하고, 수동 요청을 2B의 `manual_pwm`으로 계산한다. 반환값은 대응하는 `Cycle.outputs`의 값이다. 두 값은 같은 출력 표본의 `pwm_sample_ms`, `pwm_state_rev`, `pwm_drive_epoch`에 귀속된다. `pwm_valid_for_ms`는 표본 발행 시 남은 수명으로, 수신 장치가 자신의 시계로 노출 상한을 제한하는 데 사용한다. 장치 간 단조 시각을 빼지 않는다.
- RPi는 최신 AGV 작업 문맥으로 `reconcile`하고 이전 작업 종료 경계와 신규 작업 접수 가능 여부를 대조한다. 작업 시작은 4A 작업 첫 순번의 영속 수신에 의존하므로 AGV는 4A의 `RUN_OPENED` 첫 순번 규칙을 지켜야 한다. 9B 기동 스크립트는 기본적으로 SQLite에만 저장한다. [9C 자동 전송](../storage/README.md)을 명시적으로 켜고 외부 키 경로를 지정한 경우에만 `--firestore`를 전달한다. 첨부 파일은 전송하지 않는다. 기존 4A 업로드 대기 건수, 양쪽 저장량과 보고된 누락, RPi의 현재 작업 순번 공백을 표시한다.
- 영상 디코딩과 캔버스 그리기를 마친 뒤 렌더링 기회를 거쳐 원래 표시 토큰을 되돌려 준다. 새 그림을 그리는 동안 확인되지 않은 토큰으로 이동 샘플을 보내지 않는다. 제어와 영상에 별도 기한이 있으며, 화면이 비활성이면 echo를 중단한다. 수동 화면 영상이 멈추면 프레임 기한이 만료되어 정지를 요청한다. AGV는 실제 촬영 ID와 자체 시계로 수동 기한을 다시 판정한다.
- 단절이나 상태 만료 뒤에는 마지막 AGV 확인 시각과 정지 미확인을 표시한다. 재접속 때는 새 승인과 필요한 RESET, 모드 선택과 별도 출발을 거친다. `0 출력 확인`은 대응된 출력 API 결과를 뜻한다. 화면 표시 확인과 차체 정지에는 별도의 실제 장비 측정이 필요하다.

## 공개 연결 지점

- `Console(roles=Roles(...), max_pwm=..., destination=...)`가 화면 세션과 3A를 조합한다. `link(online)`, `receive(packet)`, `outgoing()`으로 3A 전송 계층을 연결한다. 영상 작업자는 `offer_video(VideoFrame)`을 사용한다. 저장 작업자는 `storage_context()`와 `storage_status(...)`를 사용한다.
- 브라우저 인터페이스는 `POST /api/screen`, `GET /api/state`, `GET /api/video`, `POST /api/action`이다. 화면 생성 이후 `X-Jetank-Screen`을 보낸다. 스냅샷의 Seen과 영상 응답의 `X-Frame-Token`은 발급된 화면과 연결 문맥에서만 사용한다. HTTP 성공은 로컬 접수를 의미하며 이산 명령은 AGV의 ACK와 최신 상태를 추가로 확인한다.
- 7C는 `Console(destination=handler)`로 등록한다. `DESTINATION` 요청은 지도 버전, 대조된 작업, 운영권과 0 출력이 확인된 STANDBY 또는 AUTO_READY에서만 `handler(DestinationRequest)`에 들어간다. 요청에는 목적지 ID, 작업·지도·운영권·상태 버전·출력 세대가 있다. 핸들러는 빠르게 접수 결과를 돌려주고, 후속 승인 및 실행 직전 문맥을 재검사한다. 이 훅은 경로 생성, 임무 승인, 자동 시작 권한을 부여하지 않는다.

## 검증 재현

```powershell
$env:JETANK_CONSOLE_ARTIFACTS = $art
python -B -X utf8 -m unittest agv_system.console.test_console -v
python -B -X utf8 -m agv_system.console --demo --store "$art/browser-fresh" --port 8074
```

다른 터미널에서 이미 준비된 Playwright와 Chromium을 사용한다. 번들 위치를 사용해야 한다면 `NODE_PATH`를 설정하고, 브라우저 실행 파일은 `JETANK_BROWSER`로 지정한다.

```powershell
node agv_system/console/test_browser.cjs http://127.0.0.1:8074 $art
```

아래 브라우저 회귀는 각각 새 대역 서버에서 실행한다. 유실 시험은 지정된 정지 요청만 로컬 서버 도달 전 또는 처리 후 응답 단계에서 차단한다. 저장소 시험은 두 화면과 Chromium의 포커스 에뮬레이션을 사용한다. 비운영 화면의 정지 POST를 전달하기 전에 운영 화면의 ECHO와 `AUTO_ACTIVE`의 비영 출력을 확인한다.

```powershell
python -B -S -X utf8 -m unittest agv_system.console.test_stop_confirmation agv_system.console.test_pwm -v
node agv_system/console/test_stop_browser.cjs http://127.0.0.1:8074 $art
node agv_system/console/test_stop_storage_browser.cjs http://127.0.0.1:8074 $art
```

Python 통합 시험은 서로 다른 화면의 권한 경합, 포커스 소실, 운영 연결 단절과 복구, 잠금, 7C 요청 접수, 연속 두 작업을 확인한다. 브라우저 시험은 영상 요청만 차단한 상태의 STOP, 자동·수동 전환, 두 작업, 360×640 화면 스크롤 중 정지 버튼과 상태를 확인한다. HTTP는 루프백만 허용하며 PNG와 결과 JSON을 생성물 경로에 쓴다.
