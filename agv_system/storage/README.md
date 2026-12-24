# 4A · AGV와 RPi 전송 대기 저장소

JETANK MQTT/FSM v1.1 1.2절과 2절의 로컬 저장 계층이다. Python 3.11 이상 표준 라이브러리와 [2A 공개 타입](../control/README.md)을 쓴다. 9C의 실제 Firestore 연동은 RPi의 전용 작업자에서만 Firebase SDK를 불러온다. 기본 시험에는 외부 접속이 없다. 기본값은 모두 초기 시험값이다.

## 9C · Firestore 자동 동기화

[RPi 5 화면](../panel/README.md)은 기본적으로 로컬 저장만 사용한다. [RPi 설정](../../ENVIRONMENT.md)에서 `firebase`를 활성화하고 `firebase_key`에 외부 서비스 계정 파일 경로를 지정하면 4B 서비스에 `--firestore`가 추가된다. 직접 실행하는 경우에는 `JETANK_FIRESTORE=1`과 `JETANK_FIREBASE_KEY`를 사용한다. Firebase Admin SDK의 별도 앱 `jetank-history`를 사용하며 기존 팀원 업로더와 명령 테이블을 호출하지 않는다. 키 파일은 저장소에 넣지 않는다.

| 위치 | 내용 |
|---|---|
| RPi 5의 `store` 아래 `rpi/` | 기존 SQLite 전송 대기열과 확인 상태 |
| Firestore `jetank_agv_history_v1/{item_id}` | 항목당 문서 1개. 동일 ID로 재시도 |
| `device_id`, `run_id`, `seq`, `item_id`, `kind` | 장치, 작업, 작업 내 순번 및 사건 종류. 작업 밖에서는 부팅별로 구분 |
| `payload`, `occurred_at`, `uploaded_at` | 사건 본문, AGV 단조 시각(ms), Firestore가 부여한 저장 시각. 실제 발생 순서는 작업별 순번으로 정렬 |
| Qt의 ‘기록’ 탭 | Firebase 전송 상태와 미전송 건수. 제어 연결과 별도로 확인 |

- [어댑터](firestore.py)는 고정 ID를 조회하고 없는 경우에만 문서를 생성한다. [4A 전송 함수](remote.py)가 다시 읽어 기존 계약에 따라 전체 항목을 대조한 후 SQLite에서 확정한다. 기존 문서와 내용이 다르면 덮어쓰지 않고 `ID_CONFLICT`로 보류한다. `commandTable`에는 쓰지 않는다. 실시간 영상, 인증 정보, 제어 명령, 첨부 파일은 전송하지 않는다. 향후 별도 첨부 항목을 등록해도 객체 저장 경로가 마련될 때까지 로컬에 보류한다.
- [동기화 작업자](sync.py)는 Firestore 전용 스레드에서 한 번에 1건만 처리한다. SQLite는 기존 [HistoryWorker](../console/runtime.py) 스레드만 사용한다. AGV가 연결되지 않은 동안에도 기존 대기열을 처리한다. 네트워크 전송이 늦어도 작업 접수, 상태 수신과 로컬 저장 확인은 계속한다.
- 저장 직후 응답이 사라지면 같은 문서를 다시 조회한다. 인터넷, 인증 또는 할당량 문제는 SQLite에 오류와 재시도 시각을 남긴다. 기존 항목별 지수 재시도에 더해 전체 호출 간격도 늘린다. 24초를 넘긴 작업의 뒤늦은 응답으로 확정하지 않는다. 기존 SDK 호출이 반환될 때까지 새 스레드는 만들지 않는다.
- 프로세스를 재시작하면 메모리의 전송 중 상태는 사라지고 기존 대기열을 이어간다. 4A의 정기 유지관리가 원격 확정된 본문만 회수한다. 압축된 항목의 중복 수신에는 최근 원격 확인 결과를 최대 128건, 120초까지 사용한다. 확인 근거가 없으면 별도 조회를 요청하고 AGV 재전송 때 다시 대조한다.
- 동기화를 끄면 이후 미확인 항목이 SQLite에 남는다. 다음 실행에서 같은 저장소로 동기화를 켜면 전송을 재개하므로 이전 기록도 업로드될 수 있다. 개발용 `--demo`와 `--firestore`는 동시에 지정할 수 없다.

### 2026-12-22 확인 결과

- 최초 대기 116건 중 작업 이력 103건(13·21·69건)과 작업 밖 이력 13건을 기존 팀 프로젝트에 전송했다. 업로드 전 ID 목록을 기준으로 실제 Firestore에 별도 일괄 조회를 수행해 서로 다른 ID 116개와 서버 저장 시각을 확인했다. 누락 0건, 미전송 0건, 작업 종료 2건, 중단 1건이다. 원본 영상·첨부 파일은 0건이었다.
- [test_sync.py](test_sync.py)는 실제 임시 SQLite와 로컬 Firestore 대역으로 응답 유실·재개, 인증·할당량 오류, 동일 ID 충돌과 동시 생성, 압축된 항목 재확인, 기한 초과 결과 폐기, 첨부 보류 중 작업 종료 기록 전송, 원격 응답을 기다리는 동안 새 종료 기록 수신을 검증한다. 실장치의 네트워크를 강제로 차단하거나 계정 권한·할당량을 바꾸는 시험은 하지 않았다.

## 로컬 재현

작업 폴더 최상위에서 실행한다. 작은 DB와 첨부는 각 시험의 `TemporaryDirectory`에 만들고 종료 시 제거한다. Windows에서 `TEMP`와 `TMP`를 생성물 폴더로 지정할 수 있다.

```powershell
python -B -S -X utf8 -m unittest discover -s agv_system/storage -p 'test_*.py' -v
python -B -S -X utf8 -m unittest discover -s agv_system/control -p 'test_*.py'
```

한 번의 전송을 재현하는 예다. 부팅 점검값과 사건은 합성 입력이다.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from agv_system.control import Controller
from agv_system.storage import AGVStore, RPiStore, LocalFirebase

with TemporaryDirectory() as tmp:
    root = Path(tmp)
    with AGVStore(root / "agv", create=True) as agv, RPiStore(root / "rpi", create=True) as pi:
        boot = agv.boot_report("boot1", checks_ok=True, zero_confirmed=True)
        result = Controller("boot1").step(0, boot)
        for event in result.records:
            agv.record(event)
        pi.reconcile(result.status.run_id, result.status.environment_id, result.status.map_version)
        batch = agv.next_batch()
        receipt = pi.receive(batch)
        assert agv.apply_receipt(receipt) == len(batch["items"])
        agv.maintain()
        remote = LocalFirebase()
        while pi.upload_one(remote):
            pass
        pi.maintain()
        print(agv.stats(), pi.stats())
```

## 2A·4B 연결 순서

- 장치별로 **서로 다른 전용 폴더**를 쓴다. `AGVStore(root, device_id="AGV_01", limits=..., clock=..., create=False)`와 `RPiStore`의 장치 ID는 같은 AGV를 가리킨다. 설치 시에만 `create=True`로 초기화한다. 기존 DB에 덮어쓰지 않는다. 재시작 시 기본값으로 열고 `maintain()`으로 중단된 정리를 이어간다. 한 폴더를 하나의 소유자와 하나의 SQLite 스레드에서 직렬 처리한다. 종료 시 `close()` 또는 문맥 관리자를 쓴다.
- 제어기마다 새 boot_id를 발급한다. `boot_report(boot_id, checks_ok=..., zero_confirmed=...)`에 외부 점검과 0 출력 응답을 전달한다. DB 열기 자체가 실패하면 호출자가 `BootReport(locked=None, checks_ok=False, zero_confirmed=...)`를 보내고 오류를 표시한다. 잠금 읽기 실패를 해제로 가정하거나 DB를 재생성하지 않는다.
- **정지 요청을 먼저 처리**한다. `Result.lock_write`가 있으면 `store_lock(LockWrite)` 결과인 `LockResult`를 다음 제어기 호출에 준다. 2A의 `<boot_id>:lock:<순번>` 형식과 증가 순서를 검사한다. 확정 전에는 성공 응답이 없다. 잠금 해제 승인과 RESET은 2A에서만 수행한다. 저장 실패 시 FAULT를 유지하고 현장에서 대조한다. 이미 쓰기 불능인 매체에 새 잠금을 보존할 수는 없다.
- `Result.records`를 순서대로 `agv.record(record)`에 전달한다. 성공하면 고정 item_id를 받는다. 미종료 run이 있으면 부팅 결과의 `INTERRUPTED` 사건을 반드시 저장한다. 기존 환경·지도와 정지 결과 UNKNOWN으로 경계를 닫기 전까지 새 작업을 받지 않는다. 세션·명령·임무·이동 권한을 복구하지 않는다. run 밖의 사건은 전송 묶음에서만 `@boot:<boot_id>`를 쓰고 원래 사건의 run_id는 null로 유지한다.
- `pi.disconnected()`로 상태 미확인을 표시한다. RPi는 부팅 시에도 미확인이다. 현재 연결과 버전이 검증된 AGV 상태로만 `pi.reconcile(run_id, environment_id, map_version)`을 호출한다. 유휴 상태는 `pi.reconcile(None)`이다. 직전 run이 다르면 그 run의 RUN_ENDED 또는 INTERRUPTED가 로컬에 확정되어야 한다. 이력 수신·업로드만으로 현재 run을 변경하지 않는다.
- OPEN_RUN 요청 전 양쪽 `can_open_run(new_run_id)`와 2A의 별도 허가를 확인한다. 같은 환경에서도 새 run_id를 발급한다. RUN_OPENED 저장 확정 전에는 다음 이동 절차를 열지 않는다. STOP과 모드 변경은 run을 유지한다. END_RUN은 2A의 ZERO_CONFIRMED 이후 RUN_ENDED를 저장해 최종 순번·정지 결과·누락·요약을 확정한다. RPi에서는 해당 경계 수신과 현재 상태 대조를 마친 뒤 다음 run을 연다. 이전 Firebase 전송은 기다리지 않는다.
- `StorageError` 하위의 `CapacityError`와 `Conflict`, `sqlite3.Error`, `OSError`를 기록 경로에서 처리한다. 전이 저장 실패 시 성공으로 표시하지 말고 같은 사건을 재시도한다. 마지막 쓰기 오류와 가능한 누락 구간은 화면에 남긴다. 저장 복구가 이동 허가를 발급하지 않는다.

## 전송과 재시도

1. `record`는 사건·outbox·순번·작업 경계를 하나의 트랜잭션으로 확정한다. item_id는 `[device_id, run_id, "AGV", seq]`의 정규 JSON SHA-256이다. 순번은 run마다 1부터 시작한다. 실시간 event에는 같은 Record.event_id를 쓴다. 화면용 이벤트를 별도 항목으로 다시 만들지 않는다. 이력 수신은 `log/batch`를 통한다. 주행 명령·tick·echo·영상 스트림은 저장 대상에서 제외한다.
2. `agv.next_batch(run_id=None)`는 단일 run의 미확인 항목을 최대 16건, `encode(batch)` UTF-8 기준 32 KiB까지 돌려준다. 비어 있으면 None이다. occurred_at은 원본 AGV 단조 시각 ms이고 payload에 boot_id가 있다. 발행 후 receipt 또는 재시도 기한까지 기다린다. 재발행 시 item_id는 유지하고 batch_id를 갱신한다. 인증·토픽별 장치 검사·QoS 1·Retain 해제와 제어/이력 큐 분리는 통신 계층 책임이다.
3. `pi.receive(batch, files={item_id: bytes}, remote=None)`는 항목별로 검증하고 본문과 업로드 대기를 한 트랜잭션으로 쓴다. 반환 객체를 로컬 저장 receipt로 보낸다. 필드는 batch_id, run_id, stored_ids, retry_ids이며 reasons와 장치 사용 단계 stage를 추가한다. `agv.apply_receipt(receipt)`는 마지막 발행 묶음·장치·run에 일치하는 stored_ids만 확정하고 건수를 반환한다. 누락·retry·지연된 다른 묶음·PUBACK은 정리 권한이 없다.
4. 첨부는 `agv.attach(run_id, occurred_ms, data)`로 선택 등록한다. `agv.attachment(item_id)`의 바이트는 별도 인증 경로로 전달한다. DB에는 크기와 SHA-256을 저장한다. 상대 경로는 `files/<item_id>.blob`으로 결정한다. 양쪽 모두 한도 예약 후 전용 .part에 쓰고 동기화·크기 및 해시 재검사·동일 디렉터리 이름 변경을 마친 뒤 등록한다. 파일과 SQLite는 별개이므로 중단 후 고아 파일을 회수한다.
5. `RPiStore.next_upload()`가 돌려준 Upload 한 건을 별도 작업자에서 `transfer(adapter, job)`로 처리한다. 소유 스레드에서 `finish_upload(result)`를 호출한다. `upload_one(adapter)`는 동기 시험용이다. 작업자 제한 시간을 넘겼다면 해당 ID의 `UploadResult(key, None, "OFFLINE")`로 실패를 반영하고 늦은 결과는 폐기한다. 대기 작업이 없으면 None이다. 재시작 시 메모리의 진행 표시가 해제되고 SQLite의 미확인 항목이 남는다.
6. `FirebaseAdapter.lookup(item_id)`는 미저장 시 None, 문서와 첨부까지 확정된 경우 `sha256(encode(job.item)).hexdigest()`를 반환한다. `put(job)`는 동일 고정 문서 ID와 객체 경로에 멱등 저장하며 다른 내용은 거부해야 한다. 항상 먼저 조회하고 쓰기 뒤에도 재확인한다. 실패는 `RemoteError("AUTH")`, `RemoteError("QUOTA")`, `RemoteError("OFFLINE")` 등으로 구분한다. 실패 횟수·다음 시각·경고를 저장하고 1초부터 최대 1시간까지 지수적으로 늦춘다. LocalFirebase는 메모리 대역이다.
7. `maintain(limit=64)`을 시작 시와 주기적으로 호출한다. 반환값은 이번에 정리한 본문 수다. AGV는 RPi 저장, RPi는 원격 저장을 먼저 확정하고 큰 본문부터 회수한다. 파일 삭제 뒤 DB 갱신 전에 중단돼도 다시 정리할 수 있다. 본문이 이미 없는 이전 버전의 메타데이터도 이 호출로 회수한다.

### 순번 압축과 재전송

- 종료 run은 연속 정리된 마지막 순번을 `runs.prefix`에 저장한다. 작업 밖 사건의 `@boot:<boot_id>` 묶음은 종료 순번이 없어도 매번 압축한다. `high`는 지금까지 발급하거나 수신한 최대 순번으로 유지한다. 같은 부팅에서 이어지는 사건은 다음 순번을 사용한다.
- 작업 밖 사건 중 미확인 순번 뒤에서 정리가 끝난 구간은 `boot_ranges`에 양 끝만 보존한다. 공백이 채워지면 연결된 구간을 합친다. 항목·outbox 삭제와 구간 갱신은 같은 트랜잭션이다. 공백이 처음 생길 때만 테이블을 만든다. 잠금과 실제 작업 상태는 변경하지 않는다.
- AGV에는 2A가 발급한 `<boot_id>:event:<증가 순번>`을 원래 순서대로 전달한다. 현재 부팅에서 최근 작업 밖 사건 32건은 메모리에 원본 해시와 item_id를 보관한다. 정리 후 그 범위보다 앞선 2A 순번을 다시 `record()`에 넣으면 Conflict로 거부한다. 통신 재시도에는 `next_batch()`를 사용한다. 제어기 재시작 시 이전 boot_id를 재사용하지 않는다.
- RPi는 항목 행이 있으면 저장된 전체 항목 해시를 비교한다. 행이 압축된 뒤에는 완료 요약이 남아 있어도 반드시 `receive(batch, remote=adapter)`에서 원격 해시와 대조한다. 일치한 ID만 stored_ids에 넣는다. 다른 본문은 Conflict, 원격 미지정·조회 불가·확인 정보 부재는 재확인 대상으로 retry_ids에 남긴다. 원격 장애 중에도 기존 로컬 해시로 검증되는 항목과 새로 저장할 수 있는 항목은 독립적으로 확인한다. 원격 조회를 포함한 수신 처리는 제어 경로 밖에서 실행한다.

## 용량과 화면 통계

`Limits(budget_bytes, optional_pct=80, compact_pct=90, hold_pct=95, min_free_bytes=16777216, max_file_bytes=8388608)`로 조정한다. 기본 예산은 AGV 128 MiB, RPi 512 MiB다. `directory_bytes(root)`는 해당 전용 디렉터리의 모든 일반 파일 길이를 재귀 합산한다. DB, WAL, SHM, 저널, 다운로드 임시 파일, 첨부, 로그와 캐시가 포함된다. 링크와 외부 쓰기가 없는 전용 디렉터리를 사용한다.

| 단계 | 처리 |
| --- | --- |
| NORMAL | 선택 파일은 명시적으로만 수집한다. 완료 요약은 최근 20건 중 완료 후 7일 미만만 남긴다. |
| NO_OPTIONAL · 80% | 선택 기록을 중단한다. 정리 시 완료 캐시와 저장소가 만든 불필요한 임시 파일을 회수한다. |
| COMPACT · 90% | 미확정 일반 통계를 10초로 묶고 RPi에서 신규 파일 수신을 보류한다. RPi의 receipt 단계도 AGV 통계에 반영한다. |
| HOLD · 95% | 새 작업, 일반 통계 수집·확정과 RPi의 새 통계 수신을 보류한다. 정지·오류·종료와 확인·정리에 여유 공간을 우선 쓴다. |

`sample(run_id, metric, occurred_ms, value)`은 1초 구간별 수·합·최소·최대·첫/끝 시각을 SQLite에 누적한다. `flush_stats(run_id, before_ms=...)`로 송신할 닫힌 구간만 고정 ID로 확정한다. 단절 중에는 미리 확정하지 않아야 축약할 수 있다. 대상 처리가 끝나면 True, HOLD로 남은 구간을 보류하면 False를 반환한다. 커밋 전 DB 증가분을 포함해 HOLD에 진입하거나 예약 공간이 부족하면 CapacityError가 발생할 수 있다. 보류한 구간은 공간 회복 후 다시 호출해 확정한다.

RUN_ENDED 또는 INTERRUPTED 시에도 이 제한을 적용한다. 보류되거나 공간 부족으로 확정하지 못한 통계는 첫·끝 시각과 표본 수를 `omitted_stats`로 종료 사건에 기록한다. 누락 수 갱신, 해당 임시 구간 회수와 종료 사건 저장은 함께 확정하거나 함께 롤백한다. 이미 ID가 정해진 통계와 미확인 중요 사건은 이 처리에 포함되지 않는다.

4B는 양쪽 `stats()`의 dict를 장치별로 표시한다. 저장소를 읽을 수 없으면 마지막 수치와 현재 미확인을 구분한다.

| 필드 또는 조회 | 의미 |
| --- | --- |
| role, device_id, used_bytes, limit_bytes, stage, can_open_run | 역할별 전체 사용량과 저장소의 신규 작업 접수 가능 여부 |
| pending_count, pending_bytes, oldest_pending_at, last_confirmed_at | 전송 대기 건수와 JSON 본문·파일 바이트, 가장 오래된 로컬 등록 및 최근 다음 저장소 확인 시각 |
| compacted_count, omission_count, warnings, last_error | 합쳐서 줄어든 구간 수, 보고된 누락 가능 건수, 업로드 경고별 건수, 이번 프로세스의 최근 저장 오류 |
| active_run_id, reconciled, wal_checkpoint | 마지막 작업 문맥, 저장소 대조 여부, TRUNCATE 결과의 busy·WAL 페이지·체크포인트 페이지 |
| AGV의 staged_windows, staged_oldest_at, possible_loss_ids, possible_loss_count, locked | 전송 ID 부여 전 집계 구간, 미기록 가능 사건 ID 범위와 수, 영속 잠금 확인값 |
| `progress(run_id)`, `summaries()` | run별 확정 구간·수신 공백·최종 순번·결과와 최근 완료 요약. 순번 범위 양끝을 포함한다. |

시각 필드 중 *_at 통계와 캐시·재시도는 주입 가능한 로컬 Unix 초(`clock`, 기본 `time.time`)를 쓴다. 기기별 단조 시각을 서로 빼지 않는다. DB 쓰기가 불가능한 동안 가능한 사건 누락의 첫 ID·마지막 ID·횟수는 메모리에 모아 다음 성공 기록에 싣는다. 그 전에 전원이 끊기면 저장되지 못한 범위를 모두 복원할 수 없다.

## 한계와 검증 범위

SQLite WAL과 synchronous FULL을 사용한다. 쓰기 전 첨부 크기, DB·WAL 증가 예상량, 32 KiB 처리 여유, 일반 쓰기에는 추가 32 KiB 복구 여유 및 장치의 최소 여유 공간을 확인한다. 커밋 직전 실제 페이지 증가도 확인한다. 따라서 작은 시험 예산에서는 비율 단계보다 먼저 쓰기가 거절될 수 있다. 짧은 트랜잭션 뒤 TRUNCATE 체크포인트를 요청하고 지연되면 다음 쓰기를 보류한다. 빈 페이지를 재사용하고 여유가 부족하면 유지관리에서 점진적으로 반환한다. 운영 중 WAL을 직접 지우지 않는다.

Phase 10에서 읽기 전용 감시가 SQLite 체크포인트와 겹치는 경우를 재현했다. 양쪽 저장 작업자의 SQLite 잠금 대기 한도를 요청당 15 ms로 설정했다. 개발 PC에서 3 ms 동안 읽기 잠금을 유지하면 다음 쓰기가 성공했고 80 ms 유지하면 다음 쓰기를 거절했다. [회귀 시험](test_storage.py)은 두 저장소의 잠금 지속 중 쓰기 차단과 잠금 해제 후 정상 기록을 확인한다. 제어 루프와 MQTT 명령 기한은 그대로다.

앱 예약은 파일 길이 기반이다. 할당 블록, 파일시스템 메타데이터, 외부 프로세스 쓰기와 커밋 중 순간 최대량을 물리적으로 강제하지 못한다. 운영 시 전용 영역 또는 파일시스템 할당량을 병행해야 한다. 각 run과 작업 밖 사건이 있는 부팅마다 남는 순번 정보, 아직 합쳐지지 않은 구간 및 미확인 항목도 예산에 포함된다. 전원 손실 내구성은 OS와 저장장치 동기화 동작에 의존한다.

[test_storage.py](test_storage.py)는 14의 장애·인증·용량 오류, 19의 부분 확인·유실·강제 프로세스 종료·정리 중단, 20의 320 KiB 실제 파일 증가와 2 MiB 단계별 압력·쓰기 실패, 21의 A 업로드 중 B 수동 허가, 22의 단독 재시작과 환경 대조를 시험한다. 2A 입력·시각은 합성이고 Firebase는 로컬 대역이다. 실제 Firebase·MQTT·인증·장치·모터·물리적 정지·전원 차단은 검증하지 않았다.

### 후보 f1179e60 대비 회귀 검증

Windows의 Python 3.12.14와 SQLite 3.53.1에서 같은 합성 입력으로 비교했다. 양쪽 한도는 각각 320 KiB다. `B1:event:1`부터 작업 밖 INHIBIT 160건을 16건씩 저장했다. 각 묶음에 RPi 수신, AGV receipt 반영과 정리, 로컬 Firebase 대역 업로드와 RPi 정리를 수행했다. 아래 값은 열린 DB의 **정리 직후 디렉터리 전체 파일 길이 합계**다. 8일 뒤로 시험 시계를 이동하고 양쪽을 재시작한 뒤에도 동일했다. 파일 배치와 SQLite 버전에 따라 수치는 달라질 수 있다.

| 측정 | 후보 | 수정 후 |
| --- | ---: | ---: |
| AGV 사용량 | 274,432 B | 75,776 B |
| RPi 사용량 | 187,392 B | 67,584 B |
| 장치별 items / outbox 행 | 160 / 160 | 0 / 0 |
| AGV의 `can_open_run("B")` | False | True |

- RUN_OPENED·INHIBIT·RUN_ENDED 중 두 번째 reason만 바꿔 재전송했다. 원격 대역을 제공했을 때 후보는 완료 캐시가 있으면 3건을 승인했다. 수정 후에는 정리 전·캐시 보유 중·8일 뒤 모두 원래 본문 2건을 승인하고 변경된 1건을 거부했다.
- 2 MiB 예산의 95%에서 10초 간격의 통계 40건을 확정하려 했다. 후보는 일반 대기 항목이 40건 늘면서 1,992,295 B에서 2,021,991 B로 증가했다. 수정 후에는 1,992,295 B를 유지하며 40개 구간을 보류했다.
- [test_resync.py](test_resync.py)에서 반영 전 형식의 잔여 행, 압축 중 롤백, 320건 중 162번의 지연, 재시작 후 잠금, 부분 receipt와 단절, HOLD 해제·종료·중단을 재현한다. 저장소 전용 전체 실행 명령은 위의 `unittest discover`이고 회귀 시험만 실행할 때는 `python -B -S -X utf8 -m unittest agv_system.storage.test_resync -v`를 쓴다.
