"use strict";

const byId = id => document.getElementById(id);
const set = (id, value) => {
  const node = byId(id);
  const text = String(value ?? "—");
  if (node.textContent !== text) node.textContent = text;
};
const indicator = (id, text, good) => {
  set(id, text);
  byId(id).dataset.good = String(Boolean(good));
};
const pause = ms => new Promise(resolve => setTimeout(resolve, ms));
const nextPaint = () => new Promise(resolve => requestAnimationFrame(resolve));
const foreground = () => !document.hidden && document.hasFocus();
const directions = [...document.querySelectorAll("[data-direction]")];
const canvas = byId("camera");
const context = canvas.getContext("2d", {alpha: false});
let screen, snapshot, hold, frameToken;
let focus = 0, active = false, ticking = false, closing = false;
let manualSeq = 0, lastEchoAt = -Infinity, lastEchoTick, lastManualTick;
let connectionKey, lastFrameAt = -Infinity, lastReadAt = -Infinity;
let neutralEpoch;
let focusDelivery = Promise.resolve();
const stopStorageKey = "jetank-stop-intent";
const savedStop = withStopStorage(storage => storage.getItem(stopStorageKey));
let stopIntent = ["STOP", "LOCK_STOP"].includes(savedStop) ? {op: savedStop, id: null} : undefined;
let controlRequests = new AbortController();
let controlGeneration = 0;
const isStop = op => op === "STOP" || op === "LOCK_STOP";
const blockedByStop = () => Boolean(stopIntent || snapshot?.stop_pending);

function withStopStorage(operation) {
  try {
    return operation(window.sessionStorage);
  } catch {
    // Tab persistence is optional. The live interlock and HTTP path stay in memory.
    return undefined;
  }
}

async function request(path, body, timeout = 450, keepalive = false, cancel) {
  const headers = {};
  if (screen) headers["X-Jetank-Screen"] = screen;
  if (body) headers["Content-Type"] = "application/json";
  const deadline = AbortSignal.timeout(timeout);
  const response = await fetch(path, {
    method: body ? "POST" : "GET",
    body: body ? JSON.stringify(body) : undefined,
    headers, keepalive, cache: "no-store", signal: cancel ? AbortSignal.any([deadline, cancel]) : deadline
  });
  if (!response.ok) {
    const result = await response.json();
    const error = new Error(result.error || "로컬 요청을 확인할 수 없습니다");
    error.status = response.status;
    throw error;
  }
  return response;
}

async function action(op, fields = {}, quiet = false, keepalive = false) {
  const stop = isStop(op);
  const control = !stop && !["FOCUS", "DISPLAY", "CLOSE"].includes(op);
  if (control && blockedByStop()) return false;
  const generation = controlGeneration;
  let intent;
  if (stop) {
    intent = {op: op === "LOCK_STOP" || stopIntent?.op === "LOCK_STOP" ? "LOCK_STOP" : "STOP",
              id: null};
    stopIntent = intent;
    controlGeneration++;
    controlRequests.abort();
    controlRequests = new AbortController();
    clearHold();
    neutralEpoch = undefined;
    if (snapshot) render(snapshot);
    else indicator("stop-state", "정지 미확인", false);
  }
  try {
    const pendingResponse = request("/api/action", {op, focus, seen: snapshot?.seen, ...fields},
                                    450, keepalive, control ? controlRequests.signal : undefined);
    if (stop) withStopStorage(storage => storage.setItem(stopStorageKey, intent.op));
    const response = await pendingResponse;
    if (stop || !quiet) {
      const result = await response.json();
      if (stop && stopIntent === intent && intent.op === op && typeof result.id === "string") {
        intent.id = result.id;
      }
      if (stop ? stopIntent !== intent : control && generation !== controlGeneration) return false;
      set("notice", result.destination ? JSON.stringify(result.destination) : "");
    }
    return true;
  } catch (error) {
    if (!quiet && (stop ? stopIntent === intent : !control || generation === controlGeneration)) {
      set("notice", error.message);
    }
    return false;
  }
}

function clearHold() {
  if (hold) hold.button.setAttribute("aria-pressed", "false");
  hold = null;
}

function contextKey(state) {
  return JSON.stringify([state.current, state.owner, state.state.boot_id,
                         state.state.connection_id, state.state.session_id]);
}

function changeFocus() {
  const wanted = foreground();
  if (!screen || closing || wanted === active) return;
  const previousFrame = frameToken;
  active = wanted;
  const number = ++focus;
  clearHold();
  neutralEpoch = undefined;
  frameToken = null;
  lastFrameAt = -Infinity;
  context.clearRect(0, 0, canvas.width, canvas.height);
  // A focus sequence fences delayed presence changes and input from the old foreground.
  const payload = {focus: number, active: wanted, frame: previousFrame, seq: ++manualSeq,
                   seen: snapshot?.seen};
  focusDelivery = action("FOCUS", payload, true, true);
}

function pwm(value) {
  return Array.isArray(value) && value.length === 2 && value.every(Number.isFinite)
    ? value.map(v => v.toFixed(2)).join(" / ") : "미확인";
}

function displayStore(id, stats, current) {
  const capacity = stats && Number.isFinite(stats.used_bytes) && Number.isFinite(stats.limit_bytes)
    ? `${(stats.used_bytes / 1048576).toFixed(2)} / ${(stats.limit_bytes / 1048576).toFixed(0)} MiB` : "—";
  const gaps = stats?.missing_ranges?.map(([lo, hi]) => lo === hi ? lo : `${lo}–${hi}`).join(", ");
  const fields = [
    ["상태", current ? stats.stage : stats ? "마지막 수치 · 현재 미확인" : "미확인"],
    ["미전송", stats ? `${stats.pending_count ?? "—"}건 · ${stats.pending_bytes ?? "—"} B` : "—"],
    ["사용량", capacity], ["축약", stats?.compacted_count],
    ["보고된 누락", stats?.omission_count], ["미기록 가능", stats?.possible_loss_count],
    ["수신 공백", gaps || (stats?.missing_ranges ? "없음" : "—")],
    ["마지막 저장 확인", stats?.last_confirmed_at
      ? new Date(stats.last_confirmed_at * 1000).toLocaleString("ko-KR") : "—"],
    ["가장 오래된 대기", stats?.oldest_pending_at
      ? new Date(stats.oldest_pending_at * 1000).toLocaleString("ko-KR") : "—"],
  ];
  const node = byId(id);
  const key = JSON.stringify(fields);
  if (node.dataset.value === key) return;
  node.dataset.value = key;
  node.replaceChildren(...fields.map(([name, value]) => {
    const row = document.createElement("div");
    const title = document.createElement("dt");
    const result = document.createElement("dd");
    title.textContent = name;
    result.textContent = value ?? "—";
    row.append(title, result);
    return row;
  }));
}

function render(data) {
  const s = data.state;
  const storage = data.storage;
  const stopped = data.current && data.zero_confirmed && !blockedByStop();
  const owner = active && data.owner && s.link_ok && !blockedByStop();
  const canMove = active && data.enabled && storage.opened && !blockedByStop();
  const neutralReady = canMove && s.state === "MANUAL_READY" && data.video_id != null;
  const canPress = canMove && data.armed && s.mode === "MANUAL" && data.video_id != null;
  const locked = (s.inhibits || []).includes("STOP_LOCKED");
  set("source", data.source);
  indicator("connection", data.current ? "AGV 연결" : data.transport ? "AGV 응답 미확인" : "연결 끊김", data.current);
  indicator("authority", data.owner ? (s.link_ok ? "내 운영권" : "화면 왕복 확인 중")
    : data.current && s.session_id ? "다른 화면 운영 중" : "운영권 없음", data.owner && s.link_ok);
  indicator("stop-state", stopped ? "0 출력 확인" : "정지 미확인", stopped);
  set("motion-state", data.current ? s.state : s.state ? `마지막 상태 ${s.state}` : "AGV 상태 미확인");
  indicator("frame-status", data.video_id == null ? "표시 미확인" : `표시 확인 #${data.video_id}`, data.video_id != null);
  set("requested", pwm(data.requested_pwm));
  set("applied", pwm(data.returned_pwm));
  set("physical", s.physical_stop === "UNKNOWN" || !data.current ? "미측정" : s.physical_stop);
  set("confirmed", data.last_confirmed ? new Date(data.last_confirmed).toLocaleString("ko-KR") : "—");
  set("mode", data.current ? (s.pending_mode ? `전환 중 → ${s.pending_mode}` : s.mode) : "모드 미확인");
  set("run", s.run_id ?? (data.current ? "열린 작업 없음" : "—"));
  set("environment", s.environment_id);
  set("map", s.run_id ? (s.map_version ?? "지도 없음") : "—");
  byId("stop").disabled = !data.roles.stop;
  byId("lock").disabled = !data.roles.stop;
  byId("claim").disabled = !(active && data.roles.operate && stopped
    && !s.session_id && !data.pending && s.state !== "STOPPING");
  byId("release").disabled = !(active && data.owner && data.current && !blockedByStop());
  byId("open").disabled = !(owner && data.enabled && !data.pending && storage.can_open
    && s.state === "STANDBY" && !s.run_id);
  byId("end").disabled = !(owner && s.run_id && !data.stop_pending && !data.pending);
  const canSelect = canMove && !data.pending && ["STANDBY", "MANUAL_READY", "MANUAL_ACTIVE",
    "AUTO_READY", "AUTO_ACQUIRE", "AUTO_ACTIVE"].includes(s.state);
  byId("auto").disabled = byId("manual").disabled = !canSelect;
  byId("start").disabled = !(canMove && !data.pending && s.state === "AUTO_READY" && data.auto_configured);
  byId("neutral").disabled = !(neutralReady && !hold);
  for (const button of directions) button.disabled = !canPress;
  set("manual-state", s.mode !== "MANUAL" || !data.current ? "수동 대기" :
    data.video_id == null ? "영상 확인 필요" : hold ? "누르고 있는 동안 전진" :
      data.armed ? "새 누름 대기" : "중립 확인 후 새로 누르세요");
  byId("unlock-label").hidden = !(locked && data.roles.unlock);
  byId("reset").disabled = !(owner && data.zero_confirmed && !data.pending
    && ["BLOCKED", "LINK_LOST", "STOP_LOCKED", "FAULT"].includes(s.state)
    && (!locked || data.roles.unlock && byId("unlock").checked));
  byId("destination-controls").hidden = !data.destination_available;
  byId("destination").disabled = !(canMove && data.zero_confirmed && s.map_version &&
    ["STANDBY", "AUTO_READY"].includes(s.state));
  indicator("storage-state", storage.opened ? "작업 기록 확인" :
    storage.can_open ? "신규 작업 가능" : "작업 경계 확인 중", storage.opened || storage.can_open);
  displayStore("agv-store", storage.agv, storage.agv_current);
  displayStore("rpi-store", storage.rpi, storage.rpi_current);
  set("storage-error", storage.error || storage.rpi?.last_error || storage.agv?.last_error || "");
  const last = data.requests.at(-1);
  if (stopIntent) set("command-status", `${stopIntent.op} · 정지 확인 대기`);
  else if (last) set("command-status", `${last.op} · ${last.result}${last.reason ? " · " + last.reason : ""}`);
}

function unavailable() {
  clearHold();
  frameToken = null;
  if (!snapshot) return;
  snapshot = {...snapshot, current: false, transport: false, seen: null, owner: false,
              enabled: false, zero_confirmed: false, video_id: null, armed: false,
              requested_pwm: null, returned_pwm: null,
              storage: {...snapshot.storage, agv_current: false, rpi_current: false,
                        opened: false, can_open: false}};
  render(snapshot);
}

function sendManual(down, direction, quiet = true) {
  return action("MANUAL", {down, direction, seq: ++manualSeq, frame: frameToken}, quiet);
}

function manualTick() {
  if (blockedByStop() || !snapshot?.seen || !snapshot.enabled || !active || !foreground() || !frameToken ||
      ticking || snapshot.tick === lastManualTick || performance.now() - lastReadAt >= 115) return;
  const down = Boolean(hold);
  if (!down && (neutralEpoch !== snapshot.state.drive_epoch ||
                snapshot.state.state !== "MANUAL_READY")) return;
  lastManualTick = snapshot.tick;
  ticking = true;
  void sendManual(down, hold?.direction).finally(() => { ticking = false; });
}

async function stateLoop() {
  while (!closing) {
    const began = performance.now();
    try {
      const response = await request("/api/state", undefined, 350);
      const data = await response.json();
      lastReadAt = performance.now();
      const key = contextKey(data);
      if (key !== connectionKey) {
        connectionKey = key;
        clearHold();
        neutralEpoch = undefined;
        frameToken = null;
        lastEchoTick = lastManualTick = undefined;
      }
      if (hold && (hold.epoch !== data.state.drive_epoch || !data.enabled ||
                   data.video_id == null || !active || !data.storage.opened)) clearHold();
      snapshot = data;
      if (stopIntent?.id && data.current && data.zero_confirmed && !data.stop_pending &&
          data.stop_confirmed?.includes(stopIntent.id) &&
          (stopIntent.op !== "LOCK_STOP" || data.state.inhibits.includes("STOP_LOCKED"))) {
        stopIntent = undefined;
        withStopStorage(storage => storage.removeItem(stopStorageKey));
      }
      render(data);
      changeFocus();
      if (!blockedByStop() && data.seen && active && foreground()) {
        if (data.owner && data.tick !== lastEchoTick && performance.now() - lastEchoAt >= 98) {
          lastEchoAt = performance.now();
          lastEchoTick = data.tick;
          void action("ECHO", {}, true);
        }
        manualTick();
      }
    } catch (error) {
      unavailable();
      if (error.status === 403 && !closing) {
        try {
          await openScreen();
        } catch {
          await pause(500);
        }
      }
    }
    await pause(Math.max(8, 42 - (performance.now() - began)));
  }
}

async function videoLoop() {
  while (!closing) {
    if (active && foreground()) {
      const atFocus = focus;
      const key = connectionKey;
      try {
        const response = await request("/api/video", undefined, 250);
        if (response.status === 200) {
          const token = response.headers.get("X-Frame-Token");
          const bitmap = await createImageBitmap(await response.blob());
          try {
            if (bitmap.width !== 224 || bitmap.height !== 224) throw new Error("영상 크기");
            await nextPaint();
            if (atFocus === focus && foreground() && key === connectionKey) {
              frameToken = null;
              context.drawImage(bitmap, 0, 0);
              // Leave a rendering opportunity between drawing and acknowledgement.
              await nextPaint();
              if (atFocus === focus && foreground() && key === connectionKey &&
                  await action("DISPLAY", {frame: token, focus: atFocus}, true)) {
                if (atFocus === focus && key === connectionKey) {
                  frameToken = token;
                  lastFrameAt = performance.now();
                  manualTick();
                }
              }
            }
          } finally {
            bitmap.close();
          }
        }
      } catch {
        // No acknowledgement for a failed fetch, decode or presentation.
      }
    }
    if (performance.now() - lastFrameAt > 300) {
      frameToken = null;
      context.clearRect(0, 0, canvas.width, canvas.height);
    }
    await pause(20);
  }
}

for (const button of document.querySelectorAll("[data-op]")) {
  button.addEventListener("click", async () => {
    const op = button.dataset.op;
    if (isStop(op)) {
      void action(op, {}, false, true);
      return;
    }
    const generation = controlGeneration;
    const fields = {
      mode: button.dataset.mode, environment: byId("environment-input").value,
      map: byId("map-input").value.trim() || null, destination: byId("destination-input").value,
      unlock: byId("unlock").checked
    };
    await focusDelivery;
    if (generation !== controlGeneration || blockedByStop()) return;
    clearHold();
    if (op === "RESET") byId("unlock").checked = false;
    void action(op, fields);
  });
  if (!["STOP", "LOCK_STOP"].includes(button.dataset.op)) button.disabled = true;
}
byId("unlock").addEventListener("change", () => { if (snapshot) render(snapshot); });
byId("neutral").disabled = true;
byId("neutral").addEventListener("click", () => {
  if (blockedByStop()) return;
  neutralEpoch = snapshot?.state.drive_epoch;
  manualTick();
});

function beginHold(button) {
  if (blockedByStop() || hold || !foreground() || !active || !snapshot?.seen || !snapshot.armed ||
      performance.now() - lastReadAt >= 150 || button.disabled) return false;
  hold = {button, direction: button.dataset.direction, epoch: snapshot.state.drive_epoch};
  button.setAttribute("aria-pressed", "true");
  manualTick();
  return true;
}

async function releaseHold(button) {
  if (hold?.button !== button) return;
  clearHold();
  neutralEpoch = undefined;
  const generation = controlGeneration;
  const released = frameToken && await sendManual(false);
  if (!released && generation === controlGeneration && !blockedByStop()) void action("STOP", {}, false, true);
}

for (const button of directions) {
  button.disabled = true;
  button.setAttribute("aria-pressed", "false");
  button.addEventListener("pointerdown", event => {
    if (event.button === 0 && beginHold(button)) button.setPointerCapture(event.pointerId);
  });
  for (const kind of ["pointerup", "pointercancel", "lostpointercapture"]) {
    button.addEventListener(kind, () => { void releaseHold(button); });
  }
  button.addEventListener("keydown", event => {
    if (event.code === "Space" || event.code === "Enter") {
      event.preventDefault();
      if (!event.repeat) beginHold(button);
    }
  });
  button.addEventListener("keyup", event => {
    if (event.code === "Space" || event.code === "Enter") {
      event.preventDefault();
      void releaseHold(button);
    }
  });
  button.addEventListener("blur", () => { void releaseHold(button); });
}

for (const name of ["focus", "blur"]) {
  window.addEventListener(name, changeFocus);
}
document.addEventListener("visibilitychange", changeFocus);
window.addEventListener("pagehide", () => {
  closing = true;
  clearHold();
  if (screen) void action("CLOSE", {}, true, true);
});
window.addEventListener("pageshow", event => {
  if (event.persisted) window.location.reload();
});

async function openScreen() {
  screen = (await (await request("/api/screen", {})).json()).screen;
  active = false;
  connectionKey = undefined;
  changeFocus();
}

async function main() {
  try {
    await openScreen();
    void stateLoop();
    void videoLoop();
  } catch (error) {
    set("notice", error.message);
    indicator("connection", "로컬 화면 연결 실패", false);
  }
}
void main();
