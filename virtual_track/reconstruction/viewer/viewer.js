"use strict";

const byId = (id) => document.getElementById(id);
const seek = byId("seek");
const play = byId("play");
const rate = byId("rate");
const previous = byId("previous");
const next = byId("next");
const reset = byId("reset");
const error = byId("error");
let state = null;
let timer;
let playing = false;
let busy = false;

const reasons = {
  pose_missing: "위치 입력 누락",
  pose_invalid: "위치 불명",
  pose_frame_mismatch: "위치 입력과 프레임 ID 불일치",
  pose_time_mismatch: "위치 입력과 촬영 시각 불일치",
  invalid_pose_values: "위치 좌표 또는 신뢰도 무효",
  image_unavailable: "영상 누락",
  png_missing: "녹화 영상 누락",
  missing_capture_mono_s: "촬영 시각 누락",
  missing_capture_time: "촬영 시각 누락",
  missing_frame_identity: "프레임 ID 누락",
  duplicate_or_unordered_frame: "중복 또는 역순 프레임",
  session_changed: "세션 불일치",
  outside_map: "투영 범위가 지도 밖에 있음",
  mock_pose_gap: "모의 위치 누락",
  mock_image_missing: "합성 영상 누락",
};

function updateControls() {
  const index = state?.index ?? -1;
  const count = state?.count ?? 0;
  seek.disabled = busy || !count;
  play.disabled = !playing && (busy || index >= count - 1);
  play.textContent = playing ? "일시 정지" : "재생";
  play.setAttribute("aria-pressed", String(playing));
  previous.disabled = busy || index < 0;
  next.disabled = busy || index >= count - 1;
  reset.disabled = busy || index < 0;
}

function show(payload) {
  state = payload;
  const status = state.status;
  const firstStamp = state.first_capture_s;
  const stamp = status.capture_mono_s;
  byId("elapsed").textContent = Number.isFinite(stamp) && Number.isFinite(firstStamp)
    ? `${(stamp - firstStamp).toFixed(3)}초` : "—";
  byId("screen").src = `data:image/png;base64,${state.png}`;
  seek.max = state.count - 1;
  seek.value = state.index;
  seek.setAttribute("aria-valuetext", state.index < 0 ? "첫 프레임 전" : `${state.index + 1} / ${state.count}`);
  byId("position").value = `${state.index + 1} / ${state.count}`;
  const source = byId("data-source");
  const synthetic = state.data_label === "SYNTHETIC CAMERA";
  const mock = state.mock_provider || status.mock_pose || status.mock_trajectory;
  const sourceText = `${synthetic ? "합성 영상" : "실차 녹화 영상"}${mock ? " · 모의 궤적" : " · 주입된 위치 추정"}`;
  if (source.textContent !== sourceText) source.textContent = sourceText;
  source.classList.toggle("mock", mock);
  const mapping = byId("mapping");
  mapping.classList.toggle("paused", status.state === "paused_mapping");
  mapping.textContent = {
    empty: "첫 프레임 전", mapped: "현재 관측 누적됨", paused_mapping: "지도 누적 중단",
  }[status.state];
  byId("frame-id").textContent = status.session_key
    ? `${status.session_key} / ${status.frame_id ?? "—"}` : "—";
  const confidence = status.confidence?.toFixed(2) ?? "—";
  byId("confidence").textContent = `${confidence} / ${status.mock_pose ? "모의 궤적" : status.pose_source ?? "—"}`;
  byId("pixels").textContent = `${status.observed_pixels.toLocaleString()} / ${(status.view_pixels ?? 0).toLocaleString()}`;
  byId("observation").textContent = state.index < 0
    ? "—" : `${status.has_path ? "검출" : "미검출"} / ${status.landmark ?? "—"}`;
  const codes = new Set([status.frame_reason, status.pose_reason, status.map_reason].filter(Boolean));
  const missing = Array.from(codes, (reason) => reasons[reason] ?? reason);
  if (status.missing_before) missing.push(`이전 순번 ${status.missing_before}개 누락`);
  if (status.missing_fields?.length) missing.push(...status.missing_fields);
  byId("missing").textContent = missing.join("\n") || "—";
}

function stop() {
  playing = false;
  clearTimeout(timer);
  updateControls();
}

function schedule(processingMs = 0) {
  clearTimeout(timer);
  if (!playing || busy) return;
  if (state.next_delay_s === null) {
    stop();
    return;
  }
  const wait = state.next_delay_s * 1000 / Number(rate.value) - processingMs;
  timer = setTimeout(() => move(state.index + 1), Math.max(0, wait));
}

async function move(index) {
  if (busy) return;
  busy = true;
  updateControls();
  error.hidden = true;
  const start = performance.now();
  try {
    const response = index === undefined ? await fetch("/api/state") : await fetch("/api/seek", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ index }),
    });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.error);
    show(payload);
  } catch (failure) {
    stop();
    error.textContent = `재생 요청 실패 · ${failure.message}`;
    error.hidden = false;
  } finally {
    busy = false;
    updateControls();
    schedule(performance.now() - start);
  }
}

play.addEventListener("click", () => {
  if (playing) stop();
  else {
    playing = true;
    updateControls();
    schedule();
  }
});
previous.addEventListener("click", () => { stop(); move(state.index - 1); });
next.addEventListener("click", () => { stop(); move(state.index + 1); });
reset.addEventListener("click", () => { stop(); move(-1); });
seek.addEventListener("input", () => {
  stop();
  byId("position").value = `${Number(seek.value) + 1} / ${state.count}`;
});
seek.addEventListener("change", () => move(Number(seek.value)));
rate.addEventListener("change", () => schedule());
move();
