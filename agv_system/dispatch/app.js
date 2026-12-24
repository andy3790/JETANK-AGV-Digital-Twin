"use strict";
const el = id => document.getElementById(id);
let screenKey, state, focus = 0, lastEcho, busy = false, waitingStop = false;
let stopId, generation = 0, stopSequence = 0;
const active = () => document.hasFocus() && !document.hidden;
const text = (id, value) => { el(id).textContent = value; };
const enable = (id, value) => { el(id).disabled = !value; };
const messages = {
  IDLE: "작업을 열고 자동 준비 후 목적지를 선택하세요.",
  PREVIEW: "경로와 이번 구간의 정차점을 확인한 뒤 승인하세요.",
  APPROVED: "승인 완료 · 구간 시작을 기다립니다.",
  QUEUED: "시작 접수 · AGV 응답 대기",
  RUNNING: "구간 실행 중", STOPPING: "정지 응답 대기", WAIT_FIX: "정차 위치 확인 중",
  ALTERNATIVE: "장애물 정지 · 대안 경로를 확인하세요. RESET 후 자동 준비부터 다시 진행하세요.",
  LEG_COMPLETE: "중간 정차 완료 · 자동 준비 후 다음 구간을 미리 보고 승인하세요.",
  ARRIVED: "목적지 도착 확인", CANCELLED: "임무 취소 · 새 요청이 필요합니다.",
  ABORTED: "임무 중단"
};
const reasons = {
  UNREACHABLE: "목적지까지 이용 가능한 연결이 없습니다.",
  STALE_FIX: "위치 확인 시간이 지났습니다.", FIX_MISMATCH: "현재 위치를 확인할 수 없습니다.",
  ALREADY_AT_STOP: "이미 해당 정차점에 있습니다.", STALE_ACTION: "이전 화면의 요청을 폐기했습니다.",
  PREVIEW_CHANGED: "경로가 변경됐습니다. 새로 요청하세요.", OFFLINE: "연결이 끊겼습니다.",
  STOP_UNCONFIRMED: "정지 출력 미확인", UNSUPPORTED_CAPABILITY: "지원 기능을 확인하세요."
};
function report(err) { text("error", reasons[err.message] || err.message); }
async function api(path, body) {
  const headers = {"Content-Type": "application/json"};
  if (screenKey) headers["X-Jetank-Screen"] = screenKey;
  const r = await fetch("/api/" + path, {
    method: body ? "POST" : "GET", headers, body: JSON.stringify(body),
    cache: "no-store", signal: AbortSignal.timeout(1400)
  });
  const value = await r.json();
  if (!r.ok) throw Error(value.error);
  return value;
}
function send(op, fields = {}) {
  return api("action", {op, focus, seen: state?.seen, ...fields});
}
function render() {
  const v = state || {}, s = v.state || {}, d = v.dispatch || {}, a = v.audit;
  const connected = v.current && v.transport;
  const operable = connected && active() && v.seen && !waitingStop && !v.stop_pending && !v.pending && !busy;
  const owner = operable && v.enabled, ready = owner && v.zero_confirmed && v.storage?.opened;
  const inAuto = ready && s.state === "AUTO_READY";
  text("link", !connected ? "단절 · 정지 미확인" : waitingStop || v.stop_pending ? "정지 미확인" :
       active() ? "로컬 연결" : "비활성 화면");
  text("state", connected ? s.state : "미확인");
  text("run", s.run_id?.slice(0, 8) || "—");
  text("owner", v.owner ? "이 화면" : "조회 전용");
  text("zero", connected && !waitingStop && v.zero_confirmed ? "0 출력 확인" :
       connected && v.pwm?.some(Boolean) ? v.pwm.join(" / ") : "미확인");
  enable("claim", operable && !s.session_id && v.zero_confirmed);
  enable("open", owner && s.state === "STANDBY" && v.storage?.can_open && !s.run_id);
  enable("end", owner && s.state === "STANDBY" && s.run_id);
  enable("auto", ready && s.state === "STANDBY");
  enable("reset", owner && v.zero_confirmed && ["BLOCKED", "LINK_LOST"].includes(s.state));
  const choose = inAuto && ["IDLE", "CANCELLED", "ABORTED", "ARRIVED", "LEG_COMPLETE", "ALTERNATIVE"].includes(d.phase);
  enable("target", choose);
  el("suggestion").hidden = !v.suggestion || el("target").value === v.suggestion;
  text("suggestion", "제안 선택 · " + (v.suggestion || ""));
  enable("suggestion", choose);
  enable("preview", choose);
  enable("approve", inAuto && d.phase === "PREVIEW");
  enable("start", inAuto && d.phase === "APPROVED");
  enable("obstacle", inAuto && d.phase === "APPROVED");
  if (v.stops && !el("target").options.length) {
    for (const n of v.stops) el("target").add(new Option(n.area_id + " · " + n.stop_id, n.stop_id));
  }
  const route = d.preview?.segments || [];
  if (route.length && !choose) el("target").value = d.preview.stop_id;
  for (const node of ["J", "B", "K", "X"])
    el(node).classList.toggle("here", v.position === node);
  for (const id of ["JB", "JK", "KB"]) {
    el(id).classList.toggle("selected", route.some(e => e.segment_id === id));
    el(id).classList.toggle("closed", v.blocked?.includes(id) || false);
  }
  text("where", v.position ? "위치 " + v.position : "위치 미확인");
  text("blocked", v.blocked?.length ? "차단 " + v.blocked.join(", ") : "");
  text("route", route.length ? route.map(e => e.segment_id).join(" → ") + " · " + d.preview.stop_id : "경로 미선택");
  text("phase", !connected ? "AGV 상태 미확인 · 새 출발 금지" :
       (messages[d.phase] || "운영권을 받은 뒤 작업을 여세요."));
  el("phase").classList.toggle("warning", ["ABORTED", "ALTERNATIVE"].includes(d.phase));
  const why = d.phase === "ABORTED" ? (reasons[d.reason] || d.reason) : "";
  const leg = d.outcome?.plan.leg;
  const next = ["ALTERNATIVE", "LEG_COMPLETE"].includes(d.phase);
  text("detail", [why, route[0] && (next ? "다음 후보 " : "이번 구간 ") + route[0].segment_id + " → " + route[0].stop_id,
       d.mission_id && "임무 " + d.mission_id.slice(0, 8), leg && leg.segment_id + " " + d.outcome.type,
       v.storage?.error, v.storage?.agv?.last_error].filter(Boolean).join(" · "));
  if (a) text("audit", "임무 " + a.missions + " · 중복 " + a.duplicates +
        " · 승인 전 비영 출력 " + a.unapproved + " · 비영 출력 " + a.nonzero);
}
el("suggestion").onclick = () => {
  el("target").value = state.suggestion;
  render();
};
async function refresh() {
  const before = generation;
  try {
    const next = await api("state");
    if (before !== generation) return;
    state = next;
    if (waitingStop && stopId && next.stop_confirmed.includes(stopId)) {
      waitingStop = false;
      try { sessionStorage.removeItem("pendingStop"); } catch {}
    }
    if (active() && !waitingStop && state.owner && state.seen && state.tick !== lastEcho) {
      lastEcho = state.tick;
      send("ECHO").catch(() => {});
    }
  } catch (err) {
    state = null;
    report(err);
  } finally {
    render();
    setTimeout(refresh, 75);
  }
}
function visibility() {
  if (!screenKey) return;
  generation++;
  focus++;
  send("FOCUS", {active: active()}).catch(report);
  render();
}
for (const [id, op] of Object.entries({claim:"CLAIM", open:"OPEN_RUN", reset:"RESET",
     auto:"SET_MODE", end:"END_RUN", preview:"DESTINATION", approve:"APPROVE", start:"START"})) {
  el(id).onclick = async () => {
    if (busy || waitingStop || !state || !active()) return;
    busy = true;
    text("error", "");
    const fields = {destination: el("target").value, token: state.dispatch?.token,
                    mode:"AUTO", obstacle: el("obstacle").checked};
    render();
    try {
      await send(op, fields);
      if (op === "START") el("obstacle").checked = false;
    } catch (err) { report(err); }
    finally { generation++; busy = false; }
  };
}
el("stop").onclick = async () => {
  const seq = ++stopSequence;
  generation++;
  waitingStop = true;
  stopId = null;
  try { sessionStorage.setItem("pendingStop", "1"); } catch {}
  render();
  try {
    const response = await send("STOP");
    if (seq === stopSequence) stopId = response.id;
  } catch { text("error", "정지 응답 미확인 · 연결 확인 후 정지를 다시 누르세요."); }
};
async function start() {
  try { waitingStop = !!sessionStorage.getItem("pendingStop"); } catch {}
  screenKey = (await api("screen", {})).screen;
  for (const event of ["focus", "blur"]) window.addEventListener(event, visibility);
  document.addEventListener("visibilitychange", visibility);
  window.addEventListener("pagehide", () => send("CLOSE").catch(() => {}));
  visibility();
  refresh();
}
start().catch(report);
