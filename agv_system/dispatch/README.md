# 7C · RPi 로컬 배차

[4B 콘솔](../console/README.md)의 화면·운영권·정지 확인과 목적지 훅, [7A 경로 탐색](../navigation/), [5B 임무 실행기](../missions/), [6B 차단 사건](../safety/)을 한 프로세스에서 연결한다. RPi의 로컬 브라우저와 Python만 사용한다. PC 앱, 인터넷, MQTT 브로커, Firebase, 장치 드라이버가 필요 없다. 3A 패킷은 메모리로 전달하며 4A의 AGV·RPi 대역 SQLite는 별도로 기록한다.

## PC 없는 시연

저장소 최상위에서 Python 3.11 이상과 기존 NumPy·OpenCV·Pillow 환경을 사용한다. 저장 위치는 저장소 밖의 전용 경로를 쓴다. Linux에서 다음 명령은 매번 새 실험 폴더를 만든다.

```sh
art=$(mktemp -d)
python3 -B -m agv_system.dispatch --demo --store "$art" --port 8077
```

RPi의 활성 브라우저에서 **http://127.0.0.1:8077** 을 연다. 화면이 접속하지 않으면 서버가 대신 echo를 보내지 않는다.

1. **운영권 받기 → 작업 열기 → 자동 준비** 순서로 누른다. 새 합성 작업을 열 때마다 입구 J에 배치한 대역으로 새 위치를 확인한다. 환경은 `demo`, 지도는 `v1`이다.
2. **area-B · stop-B**를 선택하고 **경로 미리보기**에서 JB와 이번 정차점을 확인한다. **이번 구간 승인**을 눌러도 계속 0 출력이다. **구간 시작**을 따로 누르면 합성 주행을 시작한다. 정상 도착 시 B 위치, 목적지 도착 확인, STANDBY와 0 출력 확인을 대조한다.
3. **작업 종료** 후 같은 화면에서 작업을 다시 열고 자동 준비한다. **area-X**를 미리 보면 도달 가능한 연결이 없다는 사유가 나온다. B를 선택해 다시 미리 보고 승인한다. **이번 구간 입구에 장애물 모의**를 선택하고 구간을 시작한다.
4. JB 차단과 정지 응답을 기다린다. **BLOCKED**에서 빨간 점선 JB와 **JK → KB** 대안을 확인한다. 입구의 장애물 모의는 한 번만 일어난다. **재점검 후 RESET → 자동 준비 → 경로 미리보기 → 이번 구간 승인 → 구간 시작**을 누른다. RESET 뒤에도 JB는 차단 상태다.
5. K는 중간 정차점이다. **자동 준비**부터 미리보기·승인·시작을 반복해 KB를 실행한다. B 도착과 0 출력을 확인하고 작업을 종료한다. 같은 프로세스의 다음 작업에도 차단은 유지된다.
6. **정지 · 임무 취소**는 출발 대기 또는 주행 중에 쓸 수 있다. 정지 응답이 유실되면 같은 버튼으로 다시 확인한다. STOP은 run을 유지한다. 이동 중 취소 등으로 정차 위치가 불명확하면 새 경로를 거절한다. 이때는 0 출력과 STANDBY를 확인하고 작업을 종료한 뒤 새 합성 작업을 연다. 시연을 마칠 때 작업 종료 후 새 작업을 열 수 있는 상태까지 확인하고 터미널에서 Ctrl+C로 닫는다.

운영 연결이 끊기면 이 모의 임무의 손실 정책은 STOP이다. 화면은 정지 미확인을 표시한다. 실제 단절 중 원격 정지는 전달되지 않을 수 있다. 복구 시 운영권을 다시 얻고 LINK_LOST의 원인 해소와 정지 응답을 확인한 뒤 RESET한다. 이전 승인과 출발은 복원하지 않는다. FAULT·잠금 해제는 이 시연의 기능에 포함하지 않는다.

## 요청과 승인 계약

- 공개 Python 진입점은 `agv_system.dispatch`이다. `Panel`은 4B `Console`의 전용 화면이다. `Simulation(panel, boot)`의 생성·`pump`·`close`는 같은 제어 스레드에서 실행한다. [실행 예제](__main__.py)가 4A 작업자를 연결한다. 그래프, 요청과 AGV 상태 갱신은 같은 잠금에서 직렬 처리한다.
- **7B**의 명시적 요청은 `Twin(destination=panel.request_from_twin)`으로 연결한다. 기본 live는 observed 제한을 유지한다. 합성 그래프 연동은 7B 전용 시험의 격리된 모의 연결에서만 허용한다. 7C는 별도 PC용 네트워크 서비스를 열지 않는다.

```python
# 7B가 명시적인 요청 1회에 보내는 평면 dict. state는 공개 상태의 필요한 필드만 사용한다.
keys = ("boot_id", "connection_id", "environment_id", "map_version", "run_id",
        "state_rev", "drive_epoch", "state", "mission_id")
intent = dict(destination_id=stop_id, revision=graph["revision"], **{k: state[k] for k in keys})
accepted = panel.request_from_twin(intent)  # bool
```

- `Panel.request_from_twin(intent) -> bool`은 잠금 안에서 필드와 현재 7A revision, 4B·AGV 문맥, 작업 기록, 정지·연결 상태와 등록된 정차점을 다시 확인한다. 기존 `Panel.request_destination(run, stop_id)`가 동일 목적지와 `approved=False`를 반환해야만 `True`다. 누락·추가 필드, 같은 문맥의 동일 목적지 중복, 과거 상태, 단절, 실행 중 교체는 기존 제안을 유지하고 `False`를 반환한다. 세션 ID·운영 토큰·권한을 PC에 보내지 않는다. 제안은 화면에만 남는다. 7B 미리보기와 재접속은 제안을 보내지 않으며 PC에서 승인·시작·MQTT 발행을 하지 않는다.
- RPi 화면은 기존 `POST /api/screen`, `GET /api/state`, `POST /api/action`과 `X-Jetank-Screen`을 사용한다. `destination_action(stop_id, focus=..., seen=..., token=...)`은 로컬 미리보기 본문을 만든다. `seen`과 `dispatch.token`은 최신 상태에서 얻는다. 토큰은 단계 변경마다 바뀐다. `APPROVE`와 `START`도 같은 destination·시점·화면 확인을 요구한다. STOP은 이 토큰에 종속되지 않는다. 외부에서 직접 START_AUTO를 보낼 수 없다.
- 4B가 발급한 `DestinationRequest`의 `destination_id`는 `stop_id`다. `Dispatch.preview`는 7A의 방향·진입로·위치 신뢰도·200 ms 미만의 AGV 시각 및 지도 확인을 사용한다. `approve`, `queue_start`, 실제 명령 소비 시 `prepare`에서 서버에 보관한 경로를 `recheck`한다. run·boot·연결·운영권·상태 버전·출력 세대·기능이 어긋나면 새 요청이 필요하다. 경로의 `approved=false`는 7A 원본 값이다. 승인 상태는 `dispatch.phase`로 구분한다.
- **별도 시작과 수신 검증**. 승인 시 요청과 경로를 고정한다. 4B 발행 경계인 `Panel.outgoing()`이 3A에 패킷을 건네기 전에 `Dispatch.bind_start`로 원래 command_id·mission_id와 전체 명령 본문을 고정한다. 통합 시 `Simulation.pump()`를 사용하고 하위 송신 큐를 직접 비우지 않는다. `prepare`는 수신 본문과 승인 요청·경로, 최신 문맥·위치를 대조해 원래 mission_id로 5B `MOVE_TO_AREA`의 `Leg` 한 개를 만든다. 5B 안쪽은 `FOLLOW_LINE/STOP`이다. 진행 중 지도 변경은 정지 사유다. 다음 구간은 다시 승인하고 시작한다.
- **재전송과 거절**. 화면 이중 클릭은 단계 토큰이 거른다. 같은 본문을 처음 한 배치에서 여러 번 받은 경우 한 번만 시작하고 각 사본에 같은 ACK를 보낸다. 획득·주행 중 동일 재전송은 5B·2A 중복 처리에 맡긴다. 7C는 최근 32개 명령의 본문과 ACK를 기억해 종료 후나 다음 임무 중에도 원래 결과를 돌려준다. 창 밖 패킷은 실행하지 않는다. 재전송은 기한을 연장하지 않는다. STOP·LOCK_STOP·충돌·연결 상실은 원래 제어 경로에서 처리하고 LOCK_STOP의 저장 확인은 4A에 요청한다.
- 같은 ID의 다른 유효 본문은 `ID_CONFLICT`로 거절한다. 최초 배치에서 충돌하면 해당 출발을 폐기한다. 정상 수락 후 변형본은 원본의 ACK를 덮어쓰지 않는다. 잘못된 형식은 2B·2A 검사에 그대로 전달한다. `START_REJECTED`에 거절 사유, 명령 ID, 수신·기대 임무 ID를 남긴다. `panel.snapshot(key)["audit"]`의 `missions`, `duplicates`, `nonzero`, `unapproved`, `replays`, `rejected`는 누적치이며 `last_rejection`은 최근 사유다.
- `Dispatch.accept_block(event, now)`은 신뢰하는 AGV의 6B `SegmentBlocked`를 받는다. 관측 세대·임무·방향·정차점·시각을 대조하고 event_id 중복을 제외한 뒤 7A `BlockEvent`의 구간별 순번을 올린다. 정지 확인은 별도다. `MissionStep.event`와 정지 후 새 Fix가 모두 확인된 경우에만 연결된 상태에서 대안을 찾는다. 합성 시연의 위치 재확인 대기 상한은 500 ms다. `UNREACHABLE`이면 경로 없이 중단한다.
- **8A 인계**에는 `dispatch.phase == "ARRIVED"`와 같은 작업·임무의 `dispatch.outcome`을 함께 사용한다. 5B의 COMPLETED, 대응 stop_request_id, zero_confirmed, 목표 정차점과 새 위치 일치를 요구한다. 중간 정차는 LEG_COMPLETE다. 4A에는 내부 FOLLOW_LINE의 CANCELLED와 상위 MOVE_TO_AREA_COMPLETED 등을 따로 저장한다. 실행 직전 현재 상태·세대·출력 차단을 다시 확인해야 한다. 물리 정지와 팔 지지 상태는 미확인이다.

## 모의 범위

- 지도는 합성 방문과 통과 근거로 만든 방향 그래프다. X는 미연결이다. JB·JK의 좌·우 지원은 합성 영상에서 5B `JunctionSelector`가 명시된 출구를 선택하고 단일선을 재획득한 경우에만 연다. 분기는 대역에서 선택하며 교차로의 제안 PWM을 출력하지 않는다. 5B에는 단일선부터 다음 정차점까지 한 구간씩 전달한다.
- 조향·위치·정차점 ID 대응과 속도는 대역이다. 5A가 합성 BGR의 접근 후보를 관측하고 5B가 감속·정지·응답을 판정한다. 모의 상한 0.2와 구간 기한 8초는 시험 설정이다. 출력은 2B MotorDouble만 소유한다. 장애물은 입구에 주입하고 6B `assess`와 사건 타입을 사용한다. 전용 시험에서는 6B SafetyDrive가 직접 발행한 사건도 확인한다.
- 그래프와 차단은 프로세스 수명 동안 유지한다. 재기동은 새로운 합성 시연이다. 이전 DB에서 경로나 권한을 되살리지 않는다. DB에 보관된 사건과 실시간 판단은 구분한다. 운영용 지도 복구, 실차 위치 확인, 실물 장애물 검출, 물리 정지·회전과 실제 RPi 성능은 미검증이다. 검증 명령과 결과 (별도 보관)를 참고한다.
