// Run against a fresh loopback --demo server. Faults are scoped to the test browser.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const {chromium} = require("playwright");

const delay = ms => new Promise(resolve => setTimeout(resolve, ms));
const moving = pwm => Array.isArray(pwm) && pwm.some(x => x > 0);

async function until(test, name, timeout = 9000) {
  const deadline = Date.now() + timeout;
  while (!await test()) {
    if (Date.now() >= deadline) throw new Error(`Timed out: ${name}`);
    await delay(25);
  }
}

async function main() {
  const [url, artifacts] = process.argv.slice(2);
  const origin = new URL(url).origin;
  assert.equal(new URL(url).hostname, "127.0.0.1");
  const browser = await chromium.launch({
    executablePath: process.env.JETANK_BROWSER,
    headless: true,
    args: ["--disable-background-networking", "--no-first-run"]
  });
  try {
    const context = await browser.newContext();
    const page = await context.newPage();
    const results = [], posts = [], samples = [], errors = [];
    let latest, fault, stale;
    page.on("pageerror", error => errors.push(error.message));
    await context.route("**/*", async route => {
      const target = new URL(route.request().url());
      assert.equal(target.origin, origin);
      if (target.pathname === "/api/state" && stale) {
        return route.fulfill({json: stale});
      }
      if (target.pathname !== "/api/action") return route.continue();
      const body = route.request().postDataJSON();
      posts.push({op: body.op, down: body.down, ms: Date.now()});
      if (!fault || body.op !== fault.op) return route.continue();
      const selected = fault;
      fault = undefined;
      selected.hit = true;
      selected.index = posts.length - 1;
      if (selected.cut === "before") return route.abort();
      const response = await route.fetch();
      selected.id = (await response.json()).id;
      selected.httpStatus = response.status();
      if (selected.cut === "after") return route.abort();
      await selected.release;
      try {
        await route.fulfill({response});
        selected.delivered = true;
      } catch {}
    });
    page.on("response", async response => {
      if (!response.ok() || new URL(response.url()).pathname !== "/api/state") return;
      try {
        latest = await response.json();
        samples.push(latest);
      } catch {}
    });
    const node = id => page.locator(`#${id}`);
    const click = id => node(id).click({timeout: 9000});
    const state = name => until(() => latest?.current && latest.state.state === name, name);
    const noControls = async () => {
      for (const id of ["start", "manual", "auto", "neutral", "reset", "claim"]) {
        assert(await node(id).isDisabled(), id);
      }
      assert(await node("stop").isEnabled());
      assert(await node("lock").isEnabled());
      assert.equal(await node("stop-state").textContent(), "정지 미확인");
    };
    const recover = async () => {
      if (!latest?.owner) {
        await until(() => !latest.state.session_id, "old session expiry");
        await click("claim");
      }
      await until(() => latest?.owner && latest.state.link_ok, "fresh echo after confirmed stop");
      if (latest.state.inhibits.includes("STOP_LOCKED")) await node("unlock").check();
      if (latest.state.state !== "STANDBY") await click("reset");
      await state("STANDBY");
      await delay(250);
      assert(!moving(latest.returned_pwm), "recovery must not restart");
    };
    const standBy = async (op, name) => {
      await click(op === "STOP" ? "stop" : "lock");
      await until(async () => latest?.current && (!name || latest.state.state === name) && latest.zero_confirmed
        && await node("stop-state").textContent() === "0 출력 확인", "matching confirmed stop");
    };
    const auto = async active => {
      await click("auto");
      await state("AUTO_READY");
      if (active) {
        await click("start");
        try {
          await state("AUTO_ACTIVE");
        } catch (error) {
          throw new Error(`${error.message}; ${JSON.stringify(latest)}; ${await node("notice").textContent()}`);
        }
        await until(() => moving(latest.returned_pwm), "automatic double PWM");
      }
    };

    await page.goto(url);
    await click("claim");
    await node("environment-input").fill("4b-stop-revision");
    await click("open");

    for (const op of ["STOP", "LOCK_STOP"]) {
      for (const cut of ["before", "after"]) {
        await auto(true);
        const injected = {op, cut};
        fault = injected;
        await click(op === "STOP" ? "stop" : "lock");
        await noControls();
        const sampleStart = samples.length;
        await delay(1250);
        await noControls();
        assert(injected.hit);
        if (cut === "after") {
          assert(injected.id && injected.httpStatus === 200);
          await until(() => latest.requests.some(item => item.id === injected.id && item.result === "APPLIED"),
                      `${op} AGV ACK after HTTP response loss`);
          await noControls();
        } else {
          assert.equal(injected.id, undefined);
          assert(latest.requests.every(item => !["STOP", "LOCK_STOP"].includes(item.op)
            || item.id !== latest.state.last_command_id));
        }
        const count = posts.slice(injected.index + 1)
          .filter(item => ["ECHO", "MANUAL"].includes(item.op)).length;
        assert.equal(count, 0);
        assert(samples.length - sampleStart >= 5, "state polling continues");
        assert(!moving(latest.returned_pwm));
        assert(!["AUTO_ACTIVE", "AUTO_ACQUIRE"].includes(latest.state.state));
        assert.equal(latest.state.motor_output, "ZERO_CONFIRMED");
        results.push({op, cut, previousState: "AUTO_ACTIVE", acceptedHttpId: injected.id ?? null,
          echoOrManualPosts: count, statePolls: samples.length - sampleStart,
          agvState: latest.state.state, motorOutput: latest.state.motor_output, returned: latest.returned_pwm});
        await standBy(op, op === "LOCK_STOP" ? "STOP_LOCKED" : undefined);
        await recover();
      }
    }

    await auto(false);
    const oldReady = latest;
    fault = {op: "LOCK_STOP", cut: "before"};
    await click("lock");
    stale = oldReady;
    await delay(220);
    await noControls();
    stale = undefined;
    await delay(650);
    await noControls();
    await page.reload();
    await until(async () => await node("command-status").textContent() === "LOCK_STOP · 정지 확인 대기",
                "unconfirmed intent survives reload");
    await noControls();
    await page.screenshot({path: path.join(artifacts, "console-stop-unconfirmed.png")});
    await standBy("LOCK_STOP", "STOP_LOCKED");
    await recover();
    results.push({op: "LOCK_STOP", cut: "before", previousState: "AUTO_READY",
      staleZeroSnapshot: true, reloadBlocked: true, startBlocked: true});

    // The older request reaches the AGV. Its HTTP response is obsolete after the second click.
    await auto(false);
    let release;
    const older = {op: "STOP", cut: "delay", release: new Promise(resolve => { release = resolve; })};
    fault = older;
    await node("stop").evaluate(button => button.click());
    await until(() => older.id, "older HTTP request applied", 420);
    fault = {op: "STOP", cut: "before"};
    await node("stop").evaluate(button => button.click());
    release();
    await delay(550);
    assert(older.delivered, "older HTTP response was delivered");
    await noControls();
    await standBy("STOP");
    await recover();
    results.push({op: "STOP", delayedOlderResponse: true, olderId: older.id, recovery: true});

    const pwmResults = {};
    for (const direction of ["forward", "left", "right"]) {
      const button = page.locator(`[data-direction="${direction}"]`);
      const expectedRatio = {forward: 1, left: .45, right: 1 / .45}[direction];
      const matches = values => moving(values) && values[0] > 0 && values[1] > 0 &&
        Math.max(...values) <= .175001 && Math.abs(values[0] / values[1] - expectedRatio) < .00001;
      let sample, attempts = 0;
      while (!sample && ++attempts <= 3) {
        if (latest.state.state !== "MANUAL_READY") await click("manual");
        await state("MANUAL_READY");
        await click("neutral");
        await until(() => button.isEnabled(), "neutral acknowledgement");
        await button.focus();
        const since = samples.length;
        await page.keyboard.down("Space");
        try {
          await until(() => {
            sample = samples.slice(since).find(v => v.current && v.state.state === "MANUAL_ACTIVE" &&
              matches(v.requested_pwm) && matches(v.returned_pwm));
            return sample;
          }, `${direction} PWM`, 2200);
        } catch (error) {
          await page.keyboard.up("Space");
          if (attempts >= 3) {
            throw new Error(`${error.message}; ${JSON.stringify(samples.slice(since).map(v =>
              [v.state.state, v.requested_pwm, v.returned_pwm]).slice(-12))}`);
          }
          await standBy("STOP", "STANDBY");
        }
      }
      pwmResults[direction] = {requested: sample.requested_pwm, returned: sample.returned_pwm, attempts};
      if (direction === "forward") {
        const injected = {op: "STOP", cut: "before"};
        fault = injected;
        await node("stop").evaluate(element => element.click());
        await page.keyboard.up("Space");
        await noControls();
        await delay(750);
        assert.equal(await button.getAttribute("aria-pressed"), "false");
        assert(injected.hit);
        assert(!posts.slice(injected.index + 1).some(item => ["MANUAL", "ECHO"].includes(item.op)));
        assert(!moving(latest.returned_pwm));
        await standBy("STOP");
        await recover();
      } else {
        await page.keyboard.up("Space");
        await until(() => latest.zero_confirmed && !moving(latest.requested_pwm)
          && !moving(latest.returned_pwm), "release cleared old PWM");
        await standBy("STOP", "STANDBY");
      }
      assert(!moving(latest.requested_pwm));
      assert(!moving(latest.returned_pwm));
    }
    await auto(false);
    assert(!moving(latest.requested_pwm) && !moving(latest.returned_pwm), "old manual PWM in AUTO_READY");
    await standBy("STOP", "STANDBY");
    await click("end");
    assert.deepEqual(errors, []);
    fs.writeFileSync(path.join(artifacts, "console-stop-revision.json"),
      JSON.stringify({source: "synthetic motor double on loopback", results, pwmResults}, null, 2) + "\n");
  } finally {
    await browser.close();
  }
}
main().catch(error => { console.error(error); process.exitCode = 1; });
