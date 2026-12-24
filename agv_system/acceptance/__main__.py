"""Run the same regression against a motor double or a 6B test adapter."""
import argparse
from importlib import import_module
import json
from pathlib import Path
import platform
import sqlite3
from tempfile import TemporaryDirectory
import traceback

from . import local, retry
from .cases import CASES, GUI_CLOSE, GUI_SILENT


def validate_registry(keys):
    if {key[:2] for key in keys} != {f"{n:02}" for n in range(1,23)}:
        raise ValueError("01~22 누락")
    missing = {GUI_CLOSE, GUI_SILENT, "08-server", "08-Wi-Fi", "08-broker"} - set(keys)
    if missing:
        raise ValueError("08 필수 시험 누락 " + ", ".join(sorted(missing)))
    missing = set(retry.RECEIPT_CASES) - set(keys)
    if missing:
        raise ValueError("19 필수 시험 누락 " + ", ".join(sorted(missing)))


def evaluate(key, base):
    expected, owner, kind, run = CASES[key]
    trace = []
    row = dict(id=key,expected=expected,owner=owner,kind=kind,evidence=key+".json",
               status="미검증",blocking=True,trace=trace)
    try:
        with TemporaryDirectory(dir=base) as temp:
            observed = run(Path(temp),trace)
        row.update(status="통과",blocking=False,observed=observed)
    except Exception as exc:
        row.update(status="실패" if isinstance(exc,AssertionError) else "미검증",
                   observed=f"{type(exc).__name__} {str(exc)[:180]}",error=traceback.format_exc())
    return row


def report(rows):
    lines = ["# v1.1 §7 격리 회귀 결과", "",
             "근거 파일은 같은 실행의 생성물 폴더 기준이다. 직접 대조를 포함한 모든 행이 통과해야 한다.",
             "모든 시각은 가상 입력이다. 차체 정지 실측은 전 항목 미검증이다.", "",
             "| 번호 | 종류 | 기대값 | 관측값 | 판정 | 근거 파일 | 담당 |",
             "|---|---|---|---|---|---|---|"]
    for row in rows:
        lines.append("| "+" | ".join(str(row[k]).replace("|","/").replace("\n"," ")
                     for k in ("id","kind","expected","observed","status","evidence","owner"))+" |")
    lines.extend(["","## 19번 준비 실행 이후 5회", "",
                  "각 칸은 시작 / 최대 / 동기화 후 순서다. 큐는 양쪽 History의 송신과 수신을 각각 센다.",
                  "", "| 경로·회차 | AGV pending | AGV 송신 | AGV 수신 | RPi pending | RPi 송신 | RPi 수신 | AGV SQLite 미확인 | 통신 잔존 B |",
                  "|---|---|---|---|---|---|---|---|---|"])
    for row in rows:
        if row["id"].startswith(("19-demo","19-direct")):
            for sample in row["trace"][1:6]:
                fields = ["AGV_pending","AGV_outbox","AGV_inbox","RPi_pending",
                          "RPi_outbox","RPi_inbox","AGV_sqlite"]
                cells = ["/".join(str(sample[phase][f]) for phase in ("start","peak","after"))
                         for f in fields]
                lines.append(f'| {row["id"]} {sample["round"]} | '+" | ".join(cells)+
                             f' | {sample["transport_bytes"]} |')
    return "\n".join(lines)+"\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",required=True,type=Path,help="새 생성물 하위 디렉터리")
    parser.add_argument("--case",action="append",help="번호 또는 세부 ID")
    parser.add_argument("--local-factory",help="6B 격리 어댑터 module:factory")
    args = parser.parse_args()
    factory = local.virtual
    if args.local_factory:
        module,name = args.local_factory.split(":")
        factory = getattr(import_module(module),name)
    local.register(factory)
    keys = sorted(CASES)
    try:
        validate_registry(keys)
    except ValueError as exc:
        parser.error(str(exc))
    if args.case:
        for part in args.case:
            if not any(part in (k,k[:2]) for k in keys):
                parser.error(part)
        keys = [k for k in keys if k in args.case or k[:2] in args.case]
    args.out.mkdir()
    rows = []
    for key in keys:
        row = evaluate(key,args.out)
        rows.append(row)
        print(key,row["status"],row["observed"],flush=True)
        (args.out/row["evidence"]).write_text(json.dumps(row,ensure_ascii=False,indent=2),
                                              encoding="utf-8")
    (args.out/"RESULTS.md").write_text(report(rows),encoding="utf-8")
    data = dict(python=platform.python_version(),sqlite=sqlite3.sqlite_version,
                factory=args.local_factory or "virtual",full=len(rows)==len(CASES),
                blocked=[r["id"] for r in rows if r["blocking"]],
                rows=[{k:v for k,v in r.items() if k!="trace"} for r in rows])
    (args.out/"index.json").write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding="utf-8")
    return int(bool(data["blocked"]))


if __name__=="__main__":
    raise SystemExit(main())
