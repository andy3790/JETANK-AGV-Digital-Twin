// Run against a fresh --demo server. Only the loopback origin is reachable.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const {chromium} = require("playwright");

async function main() {
  const [url, artifacts] = process.argv.slice(2);
  const base = new URL(url);
  assert.equal(base.hostname, "127.0.0.1");
  const browser = await chromium.launch({
    executablePath: process.env.JETANK_BROWSER,
    headless: true,
    args: ["--disable-background-networking", "--no-first-run"]
  });
  try {
    const context = await browser.newContext({viewport: {width: 1024, height: 900}});
    let freeze = false;
    const errors = [];
    const external = new Set();
    await context.route("**/*", route => {
      const target = new URL(route.request().url());
      if (target.origin !== base.origin) {
        external.add(target.origin);
        return route.abort();
      }
      if (target.pathname === "/api/video" && freeze) return route.fulfill({status: 204});
      return route.continue();
    });
    const page = await context.newPage();
    page.on("pageerror", error => errors.push(error.message));
    const wait = (id, pattern) => page.waitForFunction(([id, source]) =>
      new RegExp(source).test(document.getElementById(id).textContent), [id, pattern.source],
    {timeout: 9000});
    await page.goto(url);
    await page.locator("#claim").click({timeout: 9000});
    await wait("authority", /^내 운영권$/);
    await page.locator("#environment-input").fill("mat-local");
    await page.locator("#map-input").fill("map-demo-1");
    await page.locator("#open").click({timeout: 9000});
    await wait("storage-state", /작업 기록 확인/);
    await page.locator("#auto").click();
    await wait("motion-state", /^AUTO_READY$/);
    await page.locator("#start").click();
    await wait("motion-state", /^AUTO_ACTIVE$/);
    await wait("applied", /0\.20 \/ 0\.25/);
    await page.screenshot({path: path.join(artifacts, "console-desktop.png"), fullPage: true});
    await page.locator("#manual").click();
    await wait("motion-state", /^MANUAL_READY$/);
    await page.locator("#neutral").click({timeout: 9000});
    await wait("manual-state", /새 누름 대기/);
    const forward = page.locator('[data-direction="forward"]');
    await forward.hover();
    await page.mouse.down();
    await wait("motion-state", /^MANUAL_ACTIVE$/);
    freeze = true;
    await wait("stop-state", /^0 출력 확인$/);
    await wait("frame-status", /^표시 미확인$/);
    await wait("command-status", /^STOP · APPLIED/);
    assert.equal(await page.locator("#authority").textContent(), "내 운영권");
    await page.mouse.up();
    freeze = false;
    await wait("frame-status", /^표시 확인 #/);
    assert.equal((await page.locator("#motion-state").textContent()).trim(), "STANDBY");
    await page.setViewportSize({width: 360, height: 640});
    await page.locator("#end").scrollIntoViewIfNeeded();
    const sticky = await page.evaluate(() => ["stop", "lock", "stop-state"].every(id => {
      const r = document.getElementById(id).getBoundingClientRect();
      return r.top >= 0 && r.bottom < innerHeight && r.left >= 0 && r.right <= innerWidth;
    }));
    assert(sticky);
    await page.screenshot({path: path.join(artifacts, "console-mobile.png")});
    await page.locator("#end").click();
    await wait("storage-state", /신규 작업 가능/);
    await page.locator("#open").click();
    await wait("storage-state", /작업 기록 확인/);
    await page.locator("#end").click();
    await wait("storage-state", /신규 작업 가능/);
    assert.deepEqual(errors, []);
    assert.deepEqual([...external], []);
    fs.writeFileSync(path.join(artifacts, "console-browser.json"), JSON.stringify({
      source: "synthetic frames, motor double, loopback only", chromium: browser.version(),
      auto: true, manual: true, isolatedDisplayFreeze: true, twoRuns: true,
      externalRequests: [...external], jsErrors: errors, stickyStopAt360x640: sticky
    }, null, 2) + "\n");
  } finally {
    await browser.close();
  }
}

main().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
