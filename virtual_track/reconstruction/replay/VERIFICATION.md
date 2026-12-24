# 1A 검증 기록

2026-12-21에 S 기준 `fc5b9da35c43691b798e419d490540309486c170`의 작업 폴더에서 H의 원본을 재생했다. 이 결과는 녹화 자료와 파서의 대조다. 실차를 다시 구동하거나 위치, 속도, 정지 거리를 측정하지 않았다.

## 촬영 및 모터 보고 범위

각 범위는 장치 단조 시각의 최솟값과 최댓값(초)이다. 마지막 열은 원본 줄 순서에서 바로 앞줄보다 `mono_s`가 감소한 횟수다. 프레임, ZIP 명세, PNG 이름, 디코딩한 BGR의 RGB 표본 평균이 아래 각 세션에서 전부 대응했다.

| 세션 | 프레임 = PNG | 촬영 범위 | 모터 | 모터 보고 범위 | 이벤트 | 시각 감소 |
| --- | ---: | --- | ---: | --- | ---: | ---: |
| e70c5bbb | 1,164 | 15858.686856188 – 15915.064725698 | 1,168 | 15858.696944677 – 15915.173234187 | 1 | 739 |
| f28c3539 | 1,037 | 15926.512941788 – 15976.081433644 | 1,039 | 15926.559681631 – 15976.162523279 | 1 | 694 |
| 1c1de966 | 48 | 15987.073644108 – 15989.406706867 | 50 | 15987.097563066 – 15989.493069523 | 1 | 0 |
| 99dbb124 | 1,288 | 16002.104190664 – 16063.910381943 | 1,290 | 16002.144236550 – 16064.025210953 | 11 | 534 |
| e2bc4744 | 433 | 16076.684499021 – 16097.635441618 | 435 | 16076.693479386 – 16097.744159274 | 1 | 282 |
| a0a1856c | 391 | 16108.396514009 – 16127.205038793 | 393 | 16108.426731509 – 16127.382618377 | 1 | 227 |
| fa78eaa6 (별도 04) | 2,240 | 3774.826279235 – 3894.725284502 | 2,244 | 3774.868491266 – 3894.862321220 | 3 | 1,853 |

- 버전 12의 6개 합계는 4,361장, 모터 4,375건, 이벤트 16건이다. 세션별 마지막 촬영과 첫 촬영의 차이를 합하면 209.845083초다. 모터 보고 4,108건은 출력 API 반환, 244건은 이미 정지, 23건은 정지 API 반환이다. 정지 사유는 시작 6건, 0 명령 9건, 만료 2건, 종료 6건이다.
- 버전 12에서 원본 `mono_s` 감소 2,476건은 모터 다음 프레임 2,472건, 프레임 다음 모터 2건, 이벤트 다음 모터 2건이다. 모터 프로세스 보고와 프레임 처리 결과가 각자 시각을 기록하고 같은 로그 큐에 들어간다. 프레임을 촬영 시각으로 바꿔 원본 순서를 보면 감소는 3,887건이다. 두 기준 모두 스트림 간 순서 차이가 있다. 정렬 후 원본 줄 번호로 전 행을 대조했다.
- 버전 12에서 `1c1de966` 48장과 `99dbb124` 170장은 `track_lost`로 경로가 비고 표식 필드가 없었다. 버전 04의 `fa78eaa6`는 전체 2,240장에 표식 필드가 없고 이 중 51장의 경로가 비었다. 이 별도 세션에도 출력 만료 정지 2건이 있다.

## 전체 12개 버전, 23개 세션

`sessions.csv`와 `index.json`의 세션 키, 전체 ID, 버전, 로그 및 보관 파일 경로가 모두 일치했다. 주행 프레임 26,867개, 정지 이후 프레임 90개, 모터 27,034건, 이벤트 107건을 읽었다. 세션별 주행 프레임 ID와 모터 순번의 내부 공백·역순·중복은 0건이었다. 각 종류 안에서 촬영 시각, 모터 보고 시각, 이벤트 기록 시각의 역순·중복도 0건이었다. 버전 01·02의 주행 프레임 4,603개에는 `track_observation`이 없다.

유효 PNG는 주행 22,364장과 정지 이후 89장이다. 주행 영상 표본 평균은 모두 일치했다. 고아 PNG와 중복 PNG는 없었다. 다음 4,504개의 영상 누락을 그대로 두었다.

| 대상 | 누락 | 근거 |
| --- | ---: | --- |
| 8c37ab57, 2342231f, 5be2a568 | 1,811 + 1,346 + 737 | 카탈로그에 보관 파일이 없다. |
| 90be1c8f | 607 | 버전 02는 사건 전후 3초를 저장한다. 1~606과 정지 이후 754가 범위 밖이다. 146장만 들어 있다. |
| d28550c7 | 3 | 종료 행에 `clip_disk_space_low`가 있다. 명세 없는 원본 ZIP 부분 파일에서 1~1280을 읽었고 1281~1283은 없다. |

## 재현 및 산출물

원 시험은 Blender 5.3의 Python 3.13.13, NumPy 2.3.4와 OpenCV 4.10.0으로 진행했다. 다음 명령은 현재 [PC 환경](../../../START_HERE.md)과 [원본 자료](README.md)를 준비한 후 저장소 루트의 별도 PowerShell에서 실행한다. 산출물은 새 임시 폴더에 기록한다.

```powershell
$py = '.\.venv-pc\Scripts\python.exe'
$hdir = $env:JETANK_HANDOFF
if (-not $hdir) { throw 'JETANK_HANDOFF에 별도 보관한 원본 묶음의 경로를 지정하세요.' }
$art = Join-Path ([IO.Path]::GetTempPath()) ([guid]::NewGuid().ToString())
New-Item -ItemType Directory -Path $art | Out-Null
$env:TMP = $art
$env:TEMP = $art
$mod = 'virtual_track.reconstruction.replay'
& $py -B -X utf8 -m unittest discover -s virtual_track/reconstruction/replay/tests -v
& $py -B -X utf8 -m unittest -v virtual_track.reconstruction.replay.tests.test_replay.ReplayTest.test_missing_corrupt_and_wrong_size_do_not_shift_next_frame
$all = (Import-Csv "$hdir/sessions.csv" -Encoding UTF8).session_key
& $py -B -X utf8 -m $mod audit @all | Set-Content "$art/audit.jsonl" -Encoding ascii
& $py -B -X utf8 -m $mod --root $hdir play e70c5bbb --limit 10 | Set-Content "$art/first10.jsonl" -Encoding ascii
Get-FileHash "$art/audit.jsonl","$art/first10.jsonl" -Algorithm SHA256
```

모의 시험 9개와 실제 자료 대조 3개가 통과했다. 깨진 PNG 시험은 잘못된 서명, 없는 파일, 끝이 잘린 파일, 크기 오류 다음에 정상 5번이 제 ID로 재생되는지 검사한다. `JETANK_HANDOFF`를 지정하지 않으면 실제 자료 대조 시험 3개는 건너뛴다.

| 1A 생성물 | 내용 | SHA-256 (Windows CRLF) |
| --- | --- | --- |
| `audit.jsonl` | CSV 순서의 23개 세션 진단 | `dde948cd4d13faac687c2fc6678a5c1b47da042fadeff3e402559fe30705cd54` |
| `first10.jsonl` | e70c5bbb의 1~10번, 모두 유효 | `3fe9eeac68ab107ac0672c451b7472a5ddb8a8bd5bbdf1ee4f79bbb49cb9c220` |

## 후보 52398c6b 후속 검증

| 검증 | 후보 결과 | 수정 결과 |
| --- | --- | --- |
| 타 세션 `run_id`, `frames=[{"frame":1}, null]` | PNG가 유효 | `manifest_run_mismatch`, PNG 무효 |
| 올바른 `run_id`, 같은 손상 목록 | PNG가 유효 | `manifest_unreadable`, PNG 무효 |
| 90be1c8f의 709→711 | 주행 중 공백 0, 전체 공백 항목 없음 | 주행 중 0, 전체 710 한 건, PNG 누락 607건 |
| 60a351bb의 1444→1446 | 주행 중 공백 0, 전체 공백 항목 없음 | 주행 중 0, 전체 1445 한 건, PNG 누락 0건 |
| 1c1de966의 `command_stop` | 로그 이벤트만 반환 | 프레임 1~48, 앞뒤 잘림 모두 true, `dropped_frame_ranges=[]` |

위 환경에서 전용 시험 17개를 실행해 통과했다. 전체 23개 세션의 기존 진단 필드를 이전 결과와 비교해 모두 일치했다. 최신 6개 4,361장과 fa78eaa6 2,240장이 다시 일치했다. ZIP 명세 이벤트 102개를 모두 로그 이벤트와 연결했다. 첫 10장 출력은 이전 파일과 바이트 단위로 일치했다.

```powershell
& $py -B -X utf8 -m unittest discover -s virtual_track/reconstruction/replay/tests -v
$all = (Import-Csv "$hdir/sessions.csv" -Encoding UTF8).session_key
& $py -B -X utf8 -m $mod audit @all | Set-Content "$art/audit-review.jsonl" -Encoding ascii
& $py -B -X utf8 -m $mod play e70c5bbb --limit 10 | Set-Content "$art/first10-review.jsonl" -Encoding ascii
& $py -B -E -S -X utf8 -m $mod play 1c1de966 --stream events --raw | Set-Content "$art/1c1de966-events-review.jsonl" -Encoding ascii
Get-FileHash "$art/*review.jsonl"
```

| 1A 생성물 | SHA-256 |
| --- | --- |
| `audit-review.jsonl` | `7c2268450005855745bbb3d5fd72a91ddf6ea8b67c509830df46cc73f40f77ed` |
| `first10-review.jsonl` | `3fe9eeac68ab107ac0672c451b7472a5ddb8a8bd5bbdf1ee4f79bbb49cb9c220` |
| `1c1de966-events-review.jsonl` | `20cc325ec5f8a6992ee9d66a5bd4b2da6482a19555eeb62ef2022aa29ceac56f` |
