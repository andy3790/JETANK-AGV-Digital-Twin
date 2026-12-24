"""Read-only Qwen input/output contract. No Qt, network or vehicle APIs."""
import json
import os
from pathlib import Path
import re
import sys
from time import monotonic

from agv_system.phase12.mat import LABELS
from agv_system.phase12.fastest import PADS

QUANT = Path("phase12deploy/Qwen3-0.6B-Q4_K_M.gguf")
MODEL = QUANT
LAST = Path("phase12deploy/last-result.json")
SHADES = dict(home=("노랑","노란","노랗","노른","황색","yellow"),
              orange=("주황","오렌지","orange"), green=("초록","녹색","그린","green"),
              purple=("보라","자주색","퍼플","purple"), blue=("파랑","파란","파랗","청색","블루","blue"),
              red=("빨강","빨간","붉은","적색","레드","red"))
OUTCOME = dict(arrived="도착 확인",stopped="주행 중단",failed="확인 실패")
DETAILS = dict(link="화면 응답이 기한 안에 도착하지 않았습니다. 무선 연결과 Qt 화면 상태를 확인하세요.",
    rest="정지 후 영상이 안정됐는지 확인하지 못했습니다. 차체와 카메라를 확인하세요.",
    zero="모터 출력 0을 확인하지 못했습니다. 현장에서 정지 여부를 먼저 확인하세요.",
    cancel="사용자 또는 화면에서 정지를 요청했습니다.",expired="작업 시간이 만료됐습니다.",
    missed="정차 지점을 통과했습니다. 색상 표식과 출발 위치를 확인하세요.",
    origin="출발 기준과 일치하지 않습니다. 출발 구역과 차체 방향을 확인하세요.",
    speed_changed="예약과 출발의 속도가 일치하지 않습니다.",
    turn_lost="회전 기준 영상을 잃었습니다. 시야와 바닥 무늬를 확인하세요.",
    turn_direction="회전 방향이나 각도가 예상과 다릅니다. 차체 방향을 확인하세요.",
    turn_stalled="회전 진행을 확인하지 못했습니다. 바닥과 궤도 상태를 확인하세요.",
    input_timeout="새 주행 입력이 기한 안에 오지 않았습니다. 영상 지연을 확인하세요.",
    no_path_or_end="주행선 또는 영상 입력이 끊겼습니다. 전방 시야를 확인하세요.",
    handoff="회전 뒤 새 주행 입력을 확인하지 못했습니다. 전방 영상과 경로를 확인하세요.",
    worker="주행 프로그램의 정상 종료를 확인하지 못했습니다. 실행 기록을 확인하세요.",
    gate="입력 시간이나 출력 조건이 맞지 않습니다. 주행 기록을 확인하세요.",
    lease="모터 명령의 유효 시간이 지났습니다. 영상 처리 지연을 확인하세요.",
    wrong_branch="실제 분기와 계획이 다릅니다. 교차로와 진행 방향을 확인하세요.",
    missed_gate="경유 표식을 확인하지 못했습니다. 도로와 색상 표식을 확인하세요.")


def snapshot(packet):
    """Keep only the last terminal facts. Never forward a raw MQTT packet."""
    phase = packet.get("phase")
    if phase not in OUTCOME:
        return None
    spec = packet.get("spec") or {}
    def area(key):
        return key if isinstance(key,str) and key in LABELS else None
    spin = spec.get("mode")=="pivot"
    zero = packet.get("zero") is True
    reason = packet.get("reason")
    return dict(phase=phase,live=packet.get("live") is True,zero=zero,
                reason=reason if reason in DETAILS or reason=="finish" else "unknown",
                origin=area(spec.get("origin",None if spin or not spec else "home")),
                goal=area(packet.get("destination") or spec.get("goal")),
                previous=area(spec.get("goal")) if packet.get("change") in ("direct","pivot","lap") else None,
                turn=spin or bool(spec.get("pivot")) or packet.get("change")=="pivot")


def facts(record):
    if not record:
        return "최근 종료된 작업이 없습니다."
    parts = ["실차" if record["live"] else "기록 재생"]
    if record["origin"]:
        parts.append(LABELS[record["origin"]]+" 출발")
    if record["turn"]:
        parts.append("회전 계획 포함")
    if record["previous"] and record["previous"]!=record["goal"]:
        parts.append("원래 목표 "+LABELS[record["previous"]])
    if record["goal"]:
        parts.append("최종 목표 "+LABELS[record["goal"]])
    ok = record["zero"]
    parts += [OUTCOME[record["phase"]] if ok or record["phase"]!="arrived" else "도착 미확인",
              "출력 0 확인" if ok else "출력 0 미확인"]
    return " · ".join(parts)


def explain(record):
    if not record:
        return facts(record)
    if record["phase"]=="arrived" and record["zero"] and record["reason"]=="finish":
        return "이 작업에 기록된 오류가 없습니다."
    return DETAILS.get(record["reason"],"기록만으로 원인을 확인할 수 없습니다. 종료 기록을 확인하세요.")


def phrasing(record,kind):
    """Ground short reports in terminal events, not inferred intermediate stops."""
    reason = explain(record)
    if kind=="error":
        return [reason, "종료 기록을 확인했습니다. "+reason]
    goal = LABELS.get(record["goal"])
    prev = LABELS.get(record["previous"])
    origin = LABELS.get(record["origin"])
    ok = record["phase"]=="arrived" and record["zero"]
    parts = []
    if origin:
        parts.append(origin+" 구역에서 출발하는 작업입니다.")
    if prev and goal and prev!=goal:
        parts.append("목적지가 "+prev+"에서 "+goal+" 구역으로 변경됐습니다.")
    elif goal:
        parts.append("목표는 "+goal+" 구역입니다.")
    if record["turn"]:
        parts.append("제자리 회전이 계획에 포함됐습니다.")
    if ok:
        result = (goal+" 구역 도착과 " if goal else "작업 완료와 ")+"모터 출력 0을 확인했습니다."
    else:
        result = "완료를 확인하지 못했습니다. "+("종료 시 모터 출력은 0이었습니다." if record["zero"]
                                             else "모터 출력 0은 확인되지 않았습니다.")
        result += " "+reason.split(".")[0]+"."
    return [" ".join(parts+[result]), " ".join([result]+parts)]


def load_last(path=LAST):
    try:
        if path.stat().st_size>1024:
            return
        data = json.loads(path.read_text(encoding="utf8"))
        if (set(data)=={"live","phase","zero","reason","origin","previous","goal","turn"}
                and data["phase"] in OUTCOME and data["reason"] in (*DETAILS,"finish","unknown")
                and all(type(data[k]) is bool for k in ("live","zero","turn"))
                and all(data[k] is None or data[k] in LABELS for k in ("origin","previous","goal"))):
            return data
    except (OSError,TypeError,ValueError):
        pass


def save_last(record,path=LAST):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record),encoding="utf8")
    tmp.replace(path)


def colors(text):
    text = text.lower().replace("주황색","주황")
    return {k for k,words in SHADES.items() if any(w in text for w in words)}


def requested(text,allowed):
    keys = colors(text)
    if len(keys)!=1 or re.search(r"말고|말아|마세요|않|제외|금지|취소|정지|아니|가지\s*마|무시|안\s*가",text):
        raise ValueError("원하는 구역의 색상을 하나만 입력하세요.")
    goal = keys.pop()
    if goal not in allowed or goal not in PADS:
        raise ValueError("발견한 구역 중 현재 위치에서 갈 수 있는 다른 색상을 선택하세요.")
    return goal


def request(kind,text,record,allowed):
    text = " ".join(text.split())
    if len(text)>120 or "<|" in text:
        raise ValueError("120자 이내의 일반 문장으로 입력하세요.")
    if kind in ("summary","error"):
        if not record or (kind=="error" and record["reason"]=="finish" and record["zero"]
                          and record["phase"]=="arrived"):
            raise ValueError(explain(record))
        return dict(kind=kind,text=facts(record)+("\n"+explain(record) if kind=="error" else ""),
                    choices=phrasing(record,kind))
    if kind=="goal":
        goal = requested(text,allowed)
        return dict(kind=kind,text=text,color=SHADES[goal][-1])
    if kind!="ask" or not text:
        raise ValueError("질문을 입력하세요.")
    return dict(kind=kind,text=text)


def generate(req):
    # Run once per question. Free weights before the operator returns to the route.
    os.nice(8)
    import resource
    from llama_cpp import Llama,LlamaGrammar
    kind,text = req["kind"],req["text"]
    instruction = dict(
        summary="운행 기록에 적힌 사실만 한 문장으로 요약하세요. 추측이나 조언은 생략하세요.",
        error="기록의 중단 사유와 확인할 항목을 한 문장으로 설명하세요. 원인을 추측하지 마세요.",
        ask="AGV(Automated Guided Vehicle, 무인 운반차)에 관해 한국어로 간단히 답하세요. 현재 상태는 알 수 없고 조작 권한도 없습니다.",
        goal="Extract the destination color in English. Return the single color from the request in brackets."
    )[kind]
    if kind=="goal":
        text += " ["+req["color"]+"]"
    prompt = ("<|im_start|>system\n"+instruction+"<|im_end|>\n"
              "<|im_start|>user\n"+text+" /no_think<|im_end|>\n"
              "<|im_start|>assistant\n<think>\n\n</think>\n\n")
    start = monotonic()
    model = Llama(model_path=os.environ.get("LLAMA_MODEL_PATH") or str(MODEL),n_ctx=768,
                  n_threads=2,n_threads_batch=2,n_batch=128,verbose=False)
    kwargs = {}
    choices = [SHADES[k][-1] for k in PADS] if kind=="goal" else req.get("choices")
    if choices:
        rules = "root ::= "+" | ".join(json.dumps(v,ensure_ascii=False) for v in choices)
        kwargs["grammar"] = LlamaGrammar.from_string(rules,verbose=False)
    result = model(prompt,max_tokens=10 if kind=="goal" else 128,temperature=0.,
                   stop=["<|im_end|>","<|im_start|>"],**kwargs)
    choice = result["choices"][0]
    reply = " ".join(choice["text"].split("</think>")[-1].split())
    if choices and reply not in choices:
        raise ValueError("ungrounded answer")
    if kind=="goal":
        reply = LABELS[next(k for k in PADS if SHADES[k][-1]==reply)]
    if not reply or choice.get("finish_reason")=="length" or not re.search("[가-힣]",reply):
        raise ValueError("invalid reply")
    return dict(answer=reply,elapsed=round(monotonic()-start,3),
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__=="__main__":
    try:
        print(json.dumps(generate(json.loads(sys.stdin.buffer.readline(4096)))))
    except Exception as exc:
        print(json.dumps(dict(error=type(exc).__name__)))
