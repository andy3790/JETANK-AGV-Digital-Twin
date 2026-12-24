# 2A · JETANK v1.1 주행 상태 머신

표준 라이브러리만 사용하는 가상 시계 시험용 제어기다. 시계, 카메라, 모터, 통신, 저장소를 직접 열지 않는다. 실차 구동을 허가하는 인터페이스는 없다. 저장소 최상위에서 Python 3.11 이상으로 실행한다.

```powershell
python -B -S -X utf8 -m unittest discover -s agv_system/control -p "test_*.py" -v
python -B -S -X utf8 -m agv_system.control.example
```

[실행 예제](example.py)는 가상 시각별 결과를 JSON 한 줄씩 출력한다. [공개 타입](api.py)과 `Controller`는 모두 `agv_system.control`에서 가져온다.

```python
from agv_system.control import BootReport, Connected, Controller, Message

fsm = Controller("B7", mock_max_pwm=0.40)
r = fsm.step(0, BootReport(locked=False, checks_ok=True, zero_confirmed=True),
             Connected("C2"))
# r.status.state == "STANDBY", r.permit is None
r = fsm.step(1, Message("cmd/control", {
    "op": "CLAIM", "command_id": "K1", "boot_id": "B7",
    "connection_id": "C2", "session_id": "S9",
    "tick_id": r.tick.tick_id, "expected_rev": r.status.state_rev,
}))
# r.acks[0].result == "APPLIED", r.status.link_ok is False
```

## 호출 규칙

한 프로세스의 새 `boot_id`마다 인스턴스를 만든다. `step(now_ms, *events) -> Result`를 한 곳에서 직렬 호출한다. AGV 단조 시각은 0 이상 정수 ms이며 이전 호출 시각보다 작을 수 없다. 동시 사건은 반드시 한 호출로 묶는다. 이미 처리한 호출의 허가를 소급 취소할 수 없다. 같은 순간의 위험 관측, 오류, STOP과 잠금을 먼저 반영하고 단절 정책과 만료, 대응 응답, 일반 입력을 처리한다. `step(now_ms)`만 호출해도 기한과 tick이 진행된다. 스스로 깨어나는 타이머는 없다. 외부 루프는 입력이 없어도 50 ms 주기와 더 이른 만료 시각에 맞춰 호출해야 한다.

| 결과 필드 | 의미 |
| --- | --- |
| `status` | 최종 상태와 식별자, 세대, 금지 사유, 링크, 잠정 모드, 능력, 마지막 수동 순번. `mode`는 `state`에서 계산한다. |
| `permit` | 현재 유효한 샘플 한 건의 출력 상한과 절대 만료 시각. 없으면 비영 출력 금지. |
| `stop` | 미확인 정지 요청. 대기 중 같은 ID와 기한을 반환한다. |
| `lock_write` | 미확인 잠금 저장 요청. 정지 경로와 분리한다. |
| `tick` | 연결이 있을 때 이번 호출에서 새로 발급한 tick. 밀린 주기를 재생하지 않는다. |
| `acks`, `records`, `drops` | 이번 호출에서 발생한 응답, 기록, 샘플 폐기 사유 튜플. 각각 별도 처리한다. |

`state_rev`는 상태·제어권·작업 변경 때 증가한다. 한 호출에 여러 번 증가할 수 있다. `drive_epoch`는 정지 진입, READY 진입, 로컬 권한 전환 때 각각 증가한다. 상태 버전과 출력 세대는 서로 대체할 수 없다. 모든 식별자는 비어 있지 않은 문자열로 두고, tick·프레임·순번·버전은 정수로 준다. 예제의 짧은 문자열과 PWM·시간 설정은 대역 시험값이다.

| 상태 | 비영 출력 조건 |
| --- | --- |
| BOOT, STANDBY, MANUAL_READY, AUTO_READY, AUTO_ACQUIRE | 금지 |
| STOPPING, BLOCKED, LINK_LOST, STOP_LOCKED, FAULT | 금지 |
| MANUAL_ACTIVE | 새 중립 확인 후 새 누름, 유효한 수동 샘플과 영상 조건 |
| AUTO_ACTIVE | 별도 시작과 경로 획득 후 같은 임무·세대의 새 관측 |
| AUTO_LOCAL | 사전 검증 대역의 한 구간에서 새 세대의 새 로컬 관측 |

## 2B · 관측, 출력과 정지

- `mock_max_pwm` 기본값은 `None`이고 모드 선택을 허가하지 않는다. 시험 상한을 명시하면 수동 전진과 FOLLOW_LINE을 시험할 수 있다. 실제 구동 승인, 단일 소유권, 가속·상한 및 역회전 제한, 장치 자체 감시는 계속 2B에서 검사한다.
- 시작 시 2B가 초기 0 출력 응답과 장치 점검을 확인하고 4A의 잠금 읽기 결과를 합쳐 `BootReport`로 준다. `zero_confirmed=False`이면 정지를 다시 요청한다. `Fault(reason)`과 `Obstacle()`은 로컬 이상과 확정 장애물이다. 원인 전체 해소와 재점검을 확인했을 때만 `ChecksPassed()`를 보낸다. 이 입력만으로 금지를 해제하지 않는다.
- `Observation(boot_id, run_id, mission_id, drive_epoch, frame_id, capture_ms, path_ok, ...)`는 촬영·추론 시작 당시의 식별자를 보존한다. 프레임 ID와 촬영 시각은 한 boot에서 각각 증가해야 한다. 시작 시각보다 늦게 촬영된 서로 다른 새 프레임의 유효 경로 3회를 2초 안에 확인한다. 경로 소실 시 획득 중에는 연속 수를 초기화하고 주행 중에는 정지한다. 2B에서 3회를 중복 집계하지 않는다.
- `ViewFrame(boot_id, frame_id, capture_ms)`은 AGV 촬영 기록이다. 기본 `require_view=True`에서는 최신 카메라와 GUI의 `view_frame_id`를 따로 검사한다. `False`는 영상에 의존하지 않는 합성 입력 시험에만 사용한다. 수동은 READY 이후 발급한 tick으로 버튼 해제와 두 축 0을 보낸 뒤 더 새 tick에서 눌러야 한다. 중립도 유효기간이 있다. throttle 0~1, steering −1~1, 양수 좌회전이며 0 추진량은 즉시 0 출력이다.
- `permit`은 갱신되지 않은 채 다음 호출에도 보일 수 있다. 같은 boot·epoch의 동일 frame_id(자동) 또는 seq(수동)는 다시 전송하지 않는다. 실행 직전 최신 허가의 상태·세대·run·mission·샘플 일치와 `now_ms < expires_ms`를 재검사한다. 세대 변경 시 이전 출력 큐, 진행 중 추론, 조향 누적과 역회전 이력을 폐기한다.
- `stop`을 저장·통신보다 먼저 처리한다. 예제 60 ms의 `B7:stop:1`에 70 ms에 `StopReply("B7:stop:1", "stop_returned")`를 주면 AUTO_READY, epoch 2가 된다. `already_stopped`는 `verified=True`도 필요하다. ID 불일치, 과거 응답, 발급과 같은 배치의 응답은 인정하지 않는다. `failed` 또는 300 ms 미응답은 FAULT와 UNKNOWN이다. 새 정지로 확인을 회복해야 한다. `ZERO_CONFIRMED`는 API의 0 출력 확인이며 `physical_stop`은 항상 UNKNOWN이다.

### 장애물과 시작·복구 요청이 겹칠 때

`AUTO_READY`에서 `step(t, Obstacle(), start)`와 `step(t, start, Obstacle())`는 모두 정지를 먼저 요청한다. `start`가 직전 상태 버전으로 보낸 START_AUTO이면 정지 전환으로 버전이 바뀌어 REJECTED / REV_MISMATCH 응답을 받는다. `records`에는 INHIBIT / OBSTACLE이 남고 정지 응답 후 BLOCKED가 된다. 정상 경로 3장이 도착해도 출력 허가는 없다.

정지가 확인된 BLOCKED에서 장애물이 재발하면 기존 0 출력 확인은 유지하고 이전 점검을 무효화한다. 장애물과 같은 호출의 `ChecksPassed()`도 인정하지 않는다. 이때 유효한 세션과 현재 버전으로 보낸 RESET은 REJECTED / CHECK_REQUIRED로 거부한다. 모든 원인이 해소된 뒤 별도 호출로 새 점검 결과를 전달하고 새 command_id로 RESET을 요청해야 STANDBY까지 복귀한다. 다른 금지 사유가 함께 있으면 `status.inhibits`에서 각각 확인한다.

두 입력 순서와 단절·잠금 중 재발은 `python -B -S -X utf8 -m unittest agv_system.control.test_machine.ObstaclePriority -v`로 재현한다.

## 3A · 제어권, 원문과 ACK

`Connected(connection_id)`마다 새 ID를 쓴다. `Disconnected(connection_id)`는 현재 연결과 일치할 때만 적용한다. 3A에서 인증·대상 장치·토픽·운영 화면·해제 권한을 검사한 후 `Message(하위토픽, 본문dict, retained=False)`를 넘긴다. RETAIN 입력은 폐기한다. 결과 데이터 클래스는 `dataclasses.asdict`로 변환할 수 있다.

| 토픽 | 입력과 응답 |
| --- | --- |
| `link/echo` | boot_id, connection_id, session_id, tick_id. 실제 활성 화면이 본 tick을 그대로 쓴다. |
| `cmd/control` | 위 4개와 op, command_id, expected_rev. CLAIM → 첫 echo → OPEN_RUN → SET_MODE → 별도 START_AUTO 순서다. RELEASE와 END_RUN도 정지 응답 후 확정한다. |
| `cmd/manual` | echo 필드와 run_id, drive_epoch, seq, deadman, throttle, steering, view_frame_id. 매 세대 seq 1부터 증가하며 샘플 ACK는 없다. |
| `cmd/stop` | STOP 또는 LOCK_STOP의 op, command_id, reason. 오래된 링크 정보·버전에 의존하지 않으며 이동 필드를 받지 않는다. |

`OPEN_RUN`은 run_id, environment_id, map_version(지도 없으면 None)을 받는다. `END_RUN`과 `SET_MODE`는 현재 run_id, 모드 선택은 추가로 mode가 필요하다. 예제의 `START_AUTO`는 run_id, mission_id, task, loss_policy, max_pwm을 보낸다. STOP·모드 전환은 현 임무를 취소하고 run을 유지한다. 단절 시에도 같은 run을 보존한다. 새 연결에서 기존 세션을 승계할 수 없다.

같은 command_id와 같은 JSON 내용의 재시도는 마지막 ACK만 반환한다. 내용 변경은 ID_CONFLICT다. 새 정지에는 새 ID가 필요하다. 즉시 적용 명령은 APPLIED, 대기 작업은 ACCEPTED 뒤 APPLIED 또는 ABORTED, 검사 실패는 REJECTED다. 예제 K4는 80 ms에 ACCEPTED, 세 번째 프레임이 처리되는 145 ms에 APPLIED다. 이 시점의 허가는 325 ms에 끝난다. 이전 ACK가 뒤늦게 와도 같은 boot의 상태 버전을 되돌리지 않는다. 실행 중 일반 전이는 하나만 허용한다.

### 기한 기준

| 입력 | AGV 시각에서의 한도 |
| --- | --- |
| tick | 50 ms마다 발급, 1초 미만 보관 |
| 이산 명령 | tick 발급 후 500 ms 미만. 모드 확정 때도 재검사 |
| echo | tick 나이 250 ms 미만, 이전보다 새 tick만 허용 |
| 세션 | CLAIM 후 첫 echo까지 500 ms, 이후 마지막 유효 echo의 **tick 발급** 후 500 ms |
| 수동 | 원래 tick + 150 ms, 영상 의존 시 최신 촬영 + 200 ms와 화면 표시 프레임 촬영 + 300 ms도 적용 |
| 자동 | 촬영 + 200 ms, 획득 시작 + 2,000 ms까지 새 경로 3회 필요 |
| 출력 | 권한·입력·임무 기한과 허가 발급 + 180 ms 중 최솟값. 2B도 원래 기한과 모터 수신 후 180 ms 상한 중 이른 시각을 독립 감시 |

기한과 같은 순간에는 만료가 우선한다. 새 echo는 기존 입력의 기한을 늘리지 않는다. 300 ms 정지 응답 대기 중에는 비영 허가가 없다.

### 단절 대역

기본 정책은 STOP이다. FOLLOW_LINE에는 STOP만 허용한다. [시험의 SEGMENT와 checkpoint()](test_machine.py)는 `VerifiedMockSegment`를 출발 전에 주입하고 시험용 task와 loss_policy를 모두 `TO_CHECKPOINT`로 둔 예다. 이 조합은 후속 3A·6B와 맞출 대역용 표현이다. 입력 메시지로 대역을 켤 수 없다. run·mission·환경·지도·구간·정차점·프로필 일치, 승인된 상한 이내의 속도와 시간, 매번 명시한 CLEAR 및 `segment_confirmed=True`가 필요하다. 후자는 위치·방향·분기·정차 판단 가능 여부를 포함하는 시험 입력이다. 실제 센서·충돌·제동·정차 성능은 검증하지 않았다.

단절 시 세션과 기존 허가를 폐기한다. 기존 출력이 만료되기 전에 새 epoch의 새 관측을 준비해야 한다. echo 만료로 원격 출력 기한까지 이미 끝난 경우에도 자동 재출발을 막는다. 시험 16의 진입은 기존 허가가 살아 있을 때 명시적인 단절을 주입한다. 로컬 기한은 `min(승인 시각 + mission_timeout_ms, 마지막 echo tick 발급 시각 + max_silence_ms) - braking_ms`로 고정한다. 재접속은 기한·경로를 갱신하지 않는다. 지정점 도착 확인은 `arrived_checkpoint_id`로 받는다. 정지 응답 후 최종 목적지는 COMPLETED, 중간 정차점은 ABORTED와 CHECKPOINT_REACHED로 기록한다. 로컬 종료 시 LINK_LOST를 유지하며 새 CLAIM, echo, 재점검과 RESET이 필요하다.

## 4A · 잠금과 기록

- 미종료 작업은 `BootReport(..., interrupted_run_id="R31")`로 전달한다. INTERRUPTED 기록만 남고 이전 주행 권한은 복원되지 않는다. 저장된 잠금은 `locked=True`, 읽기 실패는 `None`으로 주면 각각 STOP_LOCKED와 FAULT로 진입한다.
- `LOCK_STOP`은 즉시 금지하고 정지 요청과 `LockWrite(request_id, locked=True)`를 함께 반환한다. 4A가 같은 요청을 중복 적용하지 않도록 ID별로 직렬 저장하고 확정 후 `LockResult(request_id, ok=True)`를 준다. 중단된 해제 뒤 더 새 잠금 요청이 오면 예전 쓰기가 나중에 덮어쓰지 않게 한다. 저장 실패는 `ok=False`로 주고 FAULT를 유지한다. 결과가 불명확하면 이동을 열지 않는다.
- 예제에서 270 ms에 발행한 K6은 280 ms 정지 확인과 290 ms 저장 확인이 모두 끝나야 APPLIED다. 재시작은 새 boot_id로 수행한다. RESET은 유효한 운영권·echo, 확인된 정지, 모든 원인 해소와 재점검이 필요하다. 잠금이 있으면 별도 `confirm_unlock=True`와 잠금 해제 저장 성공도 요구한다. 복구 상한은 STANDBY다.
- `records`는 boot별 고유 event_id, 작업 문맥, 상태 버전, 세대, type, reason, occurred_ms를 담는다. 발생 시각은 AGV 단조 시각이다. 이력과 실시간 사건에 같은 ID를 쓴다. `RUN_ENDED`는 정지 확인 후 원래 run에 귀속된다. 종료 순번·누락·요약의 영속 확정과 다음 run 접수 조정은 저장 어댑터가 담당한다. 명령 결과와 사용한 ID 집합은 프로세스 메모리에만 유지하므로 재부팅을 가로지르는 ID 생성·중복 방지와 복구 대조는 외부에서 수행한다.

## 검증 범위

`test_machine.py`의 번호는 설계안 v1.1 7절에 대응한다. 01~07은 부팅·모드 분리·경로 획득·세대 교체·수동 만료, 08~11은 연결 소실·중복·동시 금지·정지 응답, 13은 미지원 기능, 15~18은 잠금 복구와 승인 구간 대역이다. `test_every_state_output_matrix`가 13개 상태를 방문해 허가 집합을 대조한다. 합성 입력과 가상 시계만 사용한다. GUI·서버 종료는 echo 중단, Wi-Fi·브로커 장애는 연결 사건으로 대체한다. 실제 MQTT, SQLite 내구성, 실차·모터 대역 주행, 영상 재생, 물리 정지 시간과 거리 측정은 포함하지 않는다.
