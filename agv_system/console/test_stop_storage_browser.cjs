// Browser storage faults against the real loopback HTTP server and motor double.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const {chromium} = require("playwright");

const delay = ms => new Promise(resolve => setTimeout(resolve, ms));
const moving = pwm => Array.isArray(pwm) && pwm.some(value => value !== 0);

async function until(condition, name, timeout = 9000) {
  const end = Date.now() + timeout;
  while (!await condition()) {
    if (Date.now() >= end) throw new Error(`Timed out: ${name}`);
    await delay(20);
  }
}

function injectStorage(initial) {
  const key = "jetank-stop-intent";
  const getStorage = Object.getOwnPropertyDescriptor(window, "sessionStorage").get;
  const probe = window.storageTest = {fault: initial, hits: [], blur: 0, hidden: 0, connectionDrops: 0};
  window.addEventListener("blur", () => { probe.blur++; });
  document.addEventListener("visibilitychange", () => { if (document.hidden) probe.hidden++; });
  document.addEventListener("DOMContentLoaded", () => {
    const connection = document.getElementById("connection");
    new MutationObserver(() => {
      if (connection.textContent === "연결 끊김") probe.connectionDrops++;
    }).observe(connection, {childList: true});
  });
  function throwIf(operation) {
    if (probe.fault !== operation) return;
    const name = operation === "setItem" ? "QuotaExceededError" : "SecurityError";
    probe.hits.push({operation, name});
    throw new DOMException("Injected browser storage failure", name);
  }
  Object.defineProperty(window, "sessionStorage", {
    configurable: true,
    get() {
      throwIf("access");
      return getStorage.call(window);
    }
  });
  for (const operation of ["getItem", "setItem", "removeItem"]) {
    const original = Storage.prototype[operation];
    Storage.prototype[operation] = function (...args) {
      if (args[0] === key) throwIf(operation);
      return original.apply(this, args);
    };
  }
}

async function screen(browser, url, initialFault) {
  // Separate browser windows. Keep the operator window focused inside Chromium
  // so the observer can click without incidentally ending the operator's lease.
  const context = await browser.newContext();
  const page = await context.newPage();
  const cdp = await context.newCDPSession(page);
  await cdp.send("Emulation.setFocusEmulationEnabled", {enabled: true});
  await page.addInitScript(injectStorage, initialFault);
  const tab = {
    context, page, polls: 0, echoes: 0, errors: [], actions: [],
    node: id => page.locator(`#${id}`),
    probe: () => page.evaluate(() => window.storageTest),
    fault: type => page.evaluate(fault => { window.storageTest.fault = fault; }, type)
  };
  page.on("pageerror", error => tab.errors.push(error.message));
  page.on("response", async response => {
    if (!response.ok()) return;
    const pathname = new URL(response.url()).pathname;
    if (pathname === "/api/action" && response.request().postDataJSON()?.op === "ECHO") {
      tab.echoes++;
    }
    if (pathname === "/api/state") {
      try {
        tab.latest = await response.json();
        tab.polls++;
      } catch {}
    }
  });
  await context.route("**/*", async route => {
    const target = new URL(route.request().url());
    assert.equal(target.origin, new URL(url).origin);
    if (target.pathname !== "/api/action") return route.continue();
    const {op} = route.request().postDataJSON();
    tab.actions.push(op);
    const next = tab.next;
    if (!next || next.op !== op) return route.continue();
    tab.next = undefined;
    next.sent = true;
    next.index = tab.actions.length - 1;
    if (next.cut === "request") return route.abort();
    try {
      if (next.beforeSend) await next.beforeSend();
      const response = await route.fetch();
      assert.equal(response.status(), 200);
      next.id = (await response.json()).id;
      assert(next.id);
      if (next.cut === "response") return route.abort();
      await route.fulfill({response});
    } catch (error) {
      next.error = error.message;
      await route.abort().catch(() => {});
    }
  });
  tab.click = id => tab.node(id).click({timeout: 9000});
  await page.goto(url);
  await until(() => tab.latest?.current, `initial state with storage ${initialFault || "available"}`);
  return tab;
}

async function main() {
  const [url, artifacts] = process.argv.slice(2);
  assert.equal(new URL(url).hostname, "127.0.0.1");
  const browser = await chromium.launch({
    executablePath: process.env.JETANK_BROWSER,
    headless: true,
    args: ["--disable-background-networking", "--no-first-run"]
  });
  try {
    const evidence = {source: "synthetic motor double on loopback", chromium: browser.version(),
      startup: [], stops: [], loss: []};

    async function clickStop(tab, op, options = {}) {
      const attempt = {op, ...options};
      tab.next = attempt;
      // Activate the actual DOM button without window activation by Playwright.
      await tab.node(op === "STOP" ? "stop" : "lock").evaluate(button => {
        if (button.disabled) throw new Error("Stop button disabled");
        button.click();
      });
      await until(() => attempt.sent, `${op} browser POST`);
      if (attempt.cut !== "request") {
        await until(() => attempt.id || attempt.error, `${op} HTTP server response`);
        assert.ifError(attempt.error);
      }
      return attempt;
    }

    async function confirmed(tab, attempt, visible = true) {
      await until(() => {
        const state = tab.latest;
        return state?.current && state.zero_confirmed &&
          state.state.motor_output === "ZERO_CONFIRMED" &&
          state.requests.some(item => item.id === attempt.id && item.result === "APPLIED") &&
          state.stop_confirmed.includes(attempt.id) &&
          (attempt.op === "STOP" || state.state.inhibits.includes("STOP_LOCKED"));
      }, `AGV confirmation for ${attempt.op} ${attempt.id}`);
      if (visible) await until(async () =>
        await tab.node("stop-state").textContent() === "0 출력 확인", "visible 0 output");
    }

    for (const method of ["access", "getItem"]) {
      const tab = await screen(browser, url, method);
      const attempt = await clickStop(tab, "STOP");
      await confirmed(tab, attempt);
      assert((await tab.probe()).hits.some(hit => hit.operation === method && hit.name === "SecurityError"));
      assert.deepEqual(tab.errors, []);
      evidence.startup.push({method, error: "SecurityError", commandId: attempt.id});
      await tab.context.close();
    }

    const operator = await screen(browser, url);
    const observer = await screen(browser, url);
    await operator.click("claim");
    await operator.node("environment-input").fill("storage-fault-regression");
    await operator.click("open");

    async function startAuto() {
      await operator.click("auto");
      await until(() => operator.latest.state.state === "AUTO_READY", "AUTO_READY");
      await operator.click("start");
      await until(() => operator.latest.current && operator.latest.owner &&
        operator.latest.state.link_ok && operator.latest.state.state === "AUTO_ACTIVE" &&
        moving(operator.latest.returned_pwm), "AUTO_ACTIVE and actual motor output");
    }

    async function recover() {
      await until(() => operator.latest?.current && operator.latest.zero_confirmed, "operator sees stopped");
      await until(() => operator.latest.owner && operator.latest.state.link_ok ||
        !operator.latest.state.session_id, "existing or expired operating lease");
      if (!operator.latest.owner) {
        await operator.click("claim");
      }
      await until(() => operator.latest.owner && operator.latest.state.link_ok, "current operating lease");
      if (operator.latest.state.inhibits.includes("STOP_LOCKED")) await operator.node("unlock").check();
      if (operator.latest.state.state !== "STANDBY") await operator.click("reset");
      await until(() => operator.latest.state.state === "STANDBY" && operator.latest.zero_confirmed,
                  "recovered STANDBY");
      const startCount = operator.actions.filter(op => op === "START_AUTO").length;
      await delay(240);
      assert.equal(operator.latest.state.state, "STANDBY");
      assert(!moving(operator.latest.returned_pwm));
      assert.equal(operator.actions.filter(op => op === "START_AUTO").length, startCount);
    }

    async function runningWitness(before, session) {
      const echo = operator.echoes;
      await until(() => operator.echoes > echo && moving(operator.latest.returned_pwm),
                  "foreground operator echo and output while observer POST waits", 310);
      const after = await operator.probe();
      assert.equal(after.blur, before.blur);
      assert.equal(after.hidden, before.hidden);
      assert.equal(operator.latest.state.session_id, session);
      assert(operator.latest.owner && operator.latest.state.link_ok);
      assert.equal(operator.latest.state.state, "AUTO_ACTIVE");
      return {operatorEchoes: operator.echoes - echo, blurDelta: after.blur - before.blur,
        hiddenDelta: after.hidden - before.hidden, agvState: operator.latest.state.state,
        returnedPwm: operator.latest.returned_pwm};
    }

    for (const tab of [operator, observer]) {
      for (const op of ["STOP", "LOCK_STOP"]) {
        await startAuto();
        assert.equal(tab.latest.owner, tab === operator);
        await tab.fault("setItem");
        const hits = (await tab.probe()).hits.length;
        const baseline = await operator.probe();
        const session = operator.latest.state.session_id;
        let witness;
        const attempt = await clickStop(tab, op, tab === observer ? {
          beforeSend: async () => { witness = await runningWitness(baseline, session); }
        } : {});
        await confirmed(tab, attempt);
        const probe = await tab.probe();
        assert.deepEqual(probe.hits.slice(hits), [{operation: "setItem", name: "QuotaExceededError"}]);
        evidence.stops.push({role: tab === operator ? "operator" : "observer", op,
          error: "QuotaExceededError", commandId: attempt.id, agvResult: "APPLIED",
          motorOutput: tab.latest.state.motor_output, locked: tab.latest.state.inhibits.includes("STOP_LOCKED"),
          witness});
        await recover();
        await tab.fault(null);
      }
    }

    // Deny cleanup after a real write. The stale marker remains conservative
    // on reload, while the live UI still processes the matched confirmation.
    await observer.fault("removeItem");
    const polls = observer.polls;
    const drops = (await observer.probe()).connectionDrops;
    await confirmed(observer, await clickStop(observer, "STOP"));
    await until(() => observer.polls >= polls + 4, "polling survives removal failure");
    const removalProbe = await observer.probe();
    assert(removalProbe.hits.some(hit => hit.operation === "removeItem"));
    assert.equal(removalProbe.connectionDrops, drops, "storage cleanup is not a status failure");
    assert.equal(await observer.page.evaluate(() => sessionStorage.getItem("jetank-stop-intent")), "STOP");
    await observer.page.reload();
    await until(async () =>
      await observer.node("command-status").textContent() === "STOP · 정지 확인 대기", "stale marker fails closed");
    await confirmed(observer, await clickStop(observer, "STOP"));
    assert.equal(await observer.page.evaluate(() => sessionStorage.getItem("jetank-stop-intent")), null);
    evidence.removal = {error: "SecurityError", pollsContinue: true, staleMarkerRecovered: true};
    await recover();

    for (const cut of ["request", "response"]) {
      const tab = cut === "request" ? observer : operator;
      const op = cut === "request" ? "STOP" : "LOCK_STOP";
      await startAuto();
      await tab.fault("setItem");
      const hits = (await tab.probe()).hits.length;
      const lost = await clickStop(tab, op, {cut});
      const polls = tab.polls;
      if (cut === "request") {
        await delay(650);
        assert(operator.latest.owner && operator.latest.state.link_ok);
        assert.equal(operator.latest.state.state, "AUTO_ACTIVE");
        assert(!lost.id);
      } else {
        await confirmed(tab, lost, false);
        assert(!tab.actions.slice(lost.index + 1).some(action => ["ECHO", "MANUAL"].includes(action)));
      }
      await until(() => tab.polls >= polls + 4, "polling continues after combined failure");
      assert.equal(await tab.node("stop-state").textContent(), "정지 미확인");
      assert(await tab.node("start").isDisabled());
      assert(await tab.node("stop").isEnabled());
      assert(await tab.node("lock").isEnabled());
      const retry = await clickStop(tab, op);
      await confirmed(tab, retry);
      assert.notEqual(retry.id, lost.id);
      assert.equal((await tab.probe()).hits.length - hits, 2, "both storage writes failed");
      evidence.loss.push({op, cut, writeError: "QuotaExceededError", beforeRetry: "정지 미확인",
        originalCommandId: lost.id ?? null, retryCommandId: retry.id, retryConfirmed: true});
      await recover();
      await tab.fault(null);
    }

    await operator.click("end");
    assert.deepEqual(operator.errors, []);
    assert.deepEqual(observer.errors, []);
    fs.writeFileSync(path.join(artifacts, "console-stop-storage.json"),
      JSON.stringify(evidence, null, 2) + "\n");
  } finally {
    await browser.close();
  }
}
main().catch(error => { console.error(error); process.exitCode = 1; });
