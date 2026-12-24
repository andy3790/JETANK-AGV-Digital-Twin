// Exercise the browser's event handlers and replay clock without a browser process.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

function controls() {
  const elements = new Map();
  const element = (id) => {
    if (!elements.has(id)) {
      elements.set(id, {
        listeners: {},
        addEventListener(event, listener) { this.listeners[event] = listener; },
        setAttribute() {},
        classList: { toggle() {} },
      });
    }
    return elements.get(id);
  };
  const requests = [];
  const timers = new Map();
  let timerId = 0;
  element("rate").value = "1";
  vm.runInNewContext(fs.readFileSync(path.join(__dirname, "viewer.js"), "utf-8"), {
    document: { getElementById: element },
    performance: { now: () => 0 },
    setTimeout(callback, wait) {
      timers.set(++timerId, { callback, wait });
      return timerId;
    },
    clearTimeout(id) { timers.delete(id); },
    async fetch(url, options) {
      assert.ok(url === "/api/state" || url === "/api/seek");
      const index = options ? JSON.parse(options.body).index : -1;
      requests.push(index);
      const status = index < 0 ? { state: "empty", observed_pixels: 0 } : {
        state: index === 2 || index === 4 ? "paused_mapping" : "mapped",
        session_key: "demo", frame_id: index, capture_mono_s: index * 0.05,
        pose_reason: index === 2 ? "mock_pose_gap" : null,
        map_reason: index === 4 ? "outside_map" : null,
        confidence: index === 2 ? null : 0.75,
        robot_visible: index !== 2,
        mock_pose: true, observed_pixels: 300, has_path: true,
      };
      return {
        ok: true,
        async json() {
          return { index, status, count: 6, first_capture_s: 0, mock_provider: true,
                   data_label: "SYNTHETIC CAMERA", png: "", next_delay_s: index < 5 ? 0.05 : null };
        },
      };
    },
  }, { filename: "viewer.js" });
  return { element, requests, timers };
}

const flush = () => new Promise(setImmediate);

async function test() {
  const { element, requests, timers } = controls();
  const interact = async (id, event = "click") => {
    assert.equal(element(id).disabled, id === "rate" ? undefined : false);
    element(id).listeners[event]();
    await flush();
  };
  const tick = async (delay) => {
    assert.equal(timers.size, 1);
    const [id, scheduled] = timers.entries().next().value;
    assert.equal(scheduled.wait, delay);
    timers.delete(id);
    scheduled.callback();
    await flush();
  };
  await flush();
  assert.equal(element("position").value, "0 / 6");
  assert.match(element("data-source").textContent, /합성 영상.*모의 궤적/);
  await interact("next");
  assert.equal(element("position").value, "1 / 6");
  await interact("play");
  assert.equal(element("play").textContent, "일시 정지");
  await tick(50);
  element("rate").value = "2";
  await interact("rate", "change");
  await tick(25);
  assert.equal(element("missing").textContent, "모의 위치 누락");
  await interact("play");
  assert.equal(timers.size, 0);
  assert.equal(element("play").textContent, "재생");
  element("seek").value = "4";
  await interact("seek", "input");
  assert.equal(element("position").value, "5 / 6");
  await interact("seek", "change");
  assert.equal(element("mapping").textContent, "지도 누적 중단");
  assert.equal(element("missing").textContent, "투영 범위가 지도 밖에 있음");
  assert.equal(element("confidence").textContent, "0.75 / 모의 궤적");
  assert.equal(element("pixels").textContent, "300 / 0");
  await interact("previous");
  assert.equal(element("position").value, "4 / 6");
  await interact("reset");
  assert.equal(element("position").value, "0 / 6");
  assert.equal(element("pixels").textContent, "0 / 0");
  assert.deepEqual(requests, [-1, 0, 1, 2, 4, 3, -1]);
  console.log("Replay controls passed");
}

test().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
