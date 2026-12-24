# JETANK 녹화 자료 재생

`JETANK_Log_Handoff_2026-11-27` 폴더를 읽기 전용으로 연다. 한 세션의 JSONL 또는 gzip 로그를 메모리에서 정렬하고 ZIP은 풀지 않는다. 주행 정책, 장치 제어, 추정기, 뷰어를 실행하지 않는다.

## 시작하기

Python 3.10 이상을 사용한다. 영상에는 NumPy와 OpenCV가 필요하다. 모터와 이벤트만 읽을 때는 표준 라이브러리만 사용한다. [PC 설치](../../../START_HERE.md) 후 저장소 루트에서 실행한다. 아래 예시는 원본 로그 묶음을 별도로 준비해 `JETANK_HANDOFF`로 지정한 경우에만 해당한다. 자료 없이 체험하려면 [합성 주행 데모](../../../demo/README.md)를 이용한다.

```powershell
$py = '.\.venv-pc\Scripts\python.exe'
$hdir = $env:JETANK_HANDOFF
if (-not $hdir) { throw 'JETANK_HANDOFF에 별도 보관한 원본 묶음의 경로를 지정하세요.' }
$mod = 'virtual_track.reconstruction.replay'

# 첫 10장
& $py -B -X utf8 -m $mod --root $hdir play e70c5bbb --limit 10

# 모터, 원본 이벤트, 통합 순서
& $py -B -X utf8 -m $mod play e70c5bbb --stream motors --limit 5
& $py -B -X utf8 -m $mod play 99dbb124 --stream events --raw
& $py -B -X utf8 -m $mod play e70c5bbb --stream timeline --limit 10

# 원본 묶음이 있으면 실제 자료 대조 시험도 실행한다.
& $py -B -X utf8 -m unittest discover -s virtual_track/reconstruction/replay/tests -v
& $py -B -X utf8 -m $mod audit e70c5bbb f28c3539 1c1de966 99dbb124 e2bc4744 a0a1856c
& $py -B -X utf8 -m $mod audit fa78eaa6
```

`play`는 기다림 없이 한 줄에 JSON 객체 하나를 출력한다. 기본 스트림은 주행 프레임이다. `--limit`는 해당 스트림의 레코드 수로 누락 행도 센다. 디코딩한 배열은 CLI에서 픽셀 바이트의 `bgr_sha256`으로 표시한다. `--raw`를 주면 원본 필드도 출력한다. `audit`는 세션별로 전체 로그와 연결된 영상을 검사한다. 누락이나 중복은 결과에 집계하며, 종료 코드 0은 검사가 끝났다는 뜻이다. 카탈로그 조회 실패나 파싱할 수 없는 로그는 오류로 종료한다.

## Python API

```python
from itertools import islice
from virtual_track.reconstruction.replay import (
    Session, audit, iter_events, iter_frames, iter_motors, iter_timeline,
)

for frame in islice(iter_frames("e70c5bbb"), 10):
    print(frame["frame_id"], frame["capture_mono_s"], frame["valid"])

session = Session("e70c5bbb")
for motor in session.iter_motors():
    if motor["reason"] == "lease_expired":
        print(motor["seq"], motor["frame_id"], motor["mono_s"])
```

- 각 함수는 `session_key` 또는 전체 `run_id`를 받는다. 루트는 `root=` 인자, 환경 변수 `JETANK_HANDOFF`, 현재 디렉터리 순으로 결정한다. 카탈로그는 그 위치의 `index.json`이다. 여러 번 순회할 때는 `Session`의 같은 이름 메서드를 쓰면 로그를 한 번만 읽는다.
- 모든 행에 `session_key`, `kind`, `source_line`(공백 줄 포함, 1부터), `raw`(원본 객체), `frame_id`(원본 `frame`), `mono_s`, `timeline_s`, `missing_fields`가 있다. `Session.records`에는 영상 디코딩 전의 메타데이터가 원본 순서로 있다. 공유하는 중첩 객체는 읽기 전용으로 취급한다.
- `iter_timeline`은 세션 내부의 단조 시각(초)으로 안정 정렬한다. 영상은 `capture_mono_s`, 나머지는 `mono_s`를 쓴다. 동률은 원본 줄 순서이고 시각이 없는 행은 맨 뒤에 둔다. 중복 행을 버리거나 순번 사이에 행을 만들지 않는다. 헤더, 종료, `post_stop_frame`도 포함한다. 서로 다른 기동의 단조 시각을 연결하지 않는다.
- `iter_frames`는 `kind=frame`만 반환한다. `bgr`는 224×224×3 BGR uint8이다. 각 행을 꺼낼 때 `frames/{frame_id:08d}.png`를 읽고 ZIP 명세가 있으면 세션, 파일명, 촬영 시각과 카메라 PTS를 대조한다. 명세가 없는 부분 녹화도 표준 파일명으로 찾는다. 파일이 없거나 깨졌거나 대응이 모호하면 `bgr=None`, `valid=False`와 `reason`을 반환한다. 촬영 시각만 없으면 영상은 유지하고 무효로 표시한다. 도로 소실 자체는 이미지 오류가 아니다.
- `path_px`와 `landmark`는 각각 `track_observation.path`와 `.landmark`를 그대로 사용한다. 빈 경로는 `[]`로 둔다. 표식 값이 명시적인 null이면 `None`이고 키 자체가 없으면 `None`과 함께 `missing_fields`에 기록한다. 구형 `points_px`는 `raw`에만 남긴다.
- 프레임의 `policy_pwm`은 정책 요청, `command_pwm`은 전송 경계의 좌우 명령, `command_sent_mono_s`는 전송 직후 기록한 시각이다. `iter_motors`의 `seq`, `action`, `reason`, `left_pwm`, `right_pwm`과 `mono_s`는 모터 프로세스의 보고값이다. `set_motors_returned`와 `stop_returned`는 API 반환 직후, `already_stopped`는 이미 정지한 상태의 보고다. `deadline_mono_s`는 만료 기한이다. 같은 프레임의 여러 보고, 시작 시의 null 프레임, 부호 있는 PWM도 보존한다. 정지 보고로 실제 차체 정지나 속도를 확정할 수 없다.
- `iter_events`는 `event`, `cause`, `event_mono_s`와 원본 객체를 보존한다. `event_mono_s`는 클립 기준 시각이며 촬영 시각을 가리킬 수 있다. 프레임에 포함된 추론과 명령은 촬영 이후에 기록되므로 시점별 제어 상태를 읽을 때는 모터 보고 시각을 따르도록 한다.

예를 들어 `e70c5bbb`의 프레임 3에는 좌우 명령 `[0.238088, 0.23195]`가 있다. 모터 순번 4가 15858.985940563초에 이 출력을 보고했다. 기한은 15859.030729312초였고, 순번 5는 15859.061110875초에 `stop_returned/lease_expired`와 양쪽 0을 보고했다.

## 검사 결과 읽기

ZIP 명세를 읽을 때 프레임 목록보다 `run_id`를 먼저 확인한다. 세션이 다르거나 명세가 손상되면 `manifest_run_mismatch` 또는 `manifest_unreadable`로 영상을 무효 처리한다. 명세 파일이 없는 부분 ZIP은 표준 PNG 이름으로 재생하며 진단에 `manifest_missing`을 남긴다.

`iter_events`와 `iter_timeline`의 이벤트 행은 원본 로그를 `raw`로 보존한다. 클립 필드 세 개를 제외한 내용이 일치하는 ZIP 이벤트가 하나이면 `manifest_event`와 `frames`, `truncated_before`, `truncated_after`를 제공한다. `dropped_frame_ranges`는 세션의 ZIP 명세에서 가져온다. 값이 없으면 `None`이며 명시된 빈 목록은 `[]`로 유지한다. 이벤트만 재생할 때는 PNG를 디코딩하지 않는다. 진단의 `images.manifest_events`에 ZIP 이벤트 배열 전체가 있고 `images.dropped_frame_ranges`에 세션의 누락 범위가 있다.

`frame_id`는 주행 중 순번 통계다. `all_frame_id`는 정지 이후 프레임까지 포함하고 `gap_ranges`에 양 끝을 포함하는 누락 순번 범위를 제공한다. `images.missing_png`는 로그에 존재하는 영상 행의 PNG 부재를 집계한다.

`audit(key)`와 CLI가 같은 집계를 반환한다. `frame_id`, `motor_seq`의 `gaps`는 각 최솟값과 최댓값 사이에 없는 정수 수다. `duplicates`는 첫 출현을 제외한 반복 횟수, `backwards`는 값이 있는 행끼리 원본 순서로 비교한 감소 횟수다. `absent`는 사용 가능한 값이 없는 행 수다. 동일 이벤트는 원본 객체 전체로 비교한다. 서로 다른 종류의 인접 행에서 시각이 감소한 경우는 `source_mono_backwards`와 `source_timeline_backwards`의 전후 종류를 확인한다.

`images`는 정지 이후 프레임도 포함한다. `missing_png`는 표준 파일명이 없는 고유 ID 수이고 `invalid`는 무효 행 수를 사유별로 센다. 명세가 없거나 판독할 수 없으면 `manifest_error`를 확인한다. `sampled_rgb`는 디코딩된 주행 영상에서 8픽셀 간격으로 RGB 평균을 다시 계산해 `sampled_image.mean_rgb`와 비교한다. 이 표본 비교는 파일 전체의 동일성을 증명하지 않는다. 불일치는 별도 집계하므로 `valid`와 함께 확인한다.

실제 묶음의 세션별 수치, 모의 시험 명령과 산출물은 [검증 기록](VERIFICATION.md)에 정리했다.
