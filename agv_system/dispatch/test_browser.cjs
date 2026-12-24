// A fresh --demo server only. Abort any page request outside the loopback origin.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const {chromium} = require("playwright");

async function main() {
  const [url, dir] = process.argv.slice(2);
  const origin = new URL(url);
  assert.equal(origin.hostname, "127.0.0.1");
  const browser = await chromium.launch({headless:true, executablePath:process.env.JETANK_BROWSER,
    args:["--disable-background-networking", "--no-first-run"]});
  const page = await browser.newPage({viewport:{width:1024, height:800}});
  const errors = [], results = [];
  let latest;
  try {
    page.setDefaultTimeout(8500);
    page.on("pageerror", err => errors.push(err.message));
    page.on("response", async response => {
      if (response.url().endsWith("/api/state") && response.ok()) {
        try { latest = await response.json(); } catch {}
      }
    });
    await page.route("**/*", route => {
      if (new URL(route.request().url()).origin === origin.origin) return route.continue();
      errors.push("external request");
      return route.abort();
    });
    const click = id => page.locator("#" + id).click();
    const wait = async (id, value) => {
      await page.waitForFunction(([id, value]) =>
        document.getElementById(id).textContent.includes(value), [id, value]);
    };
    const capture = async name => {
      await page.screenshot({path:path.join(dir, name + ".png"), fullPage:true});
      const {dispatch, blocked, audit, state, zero_confirmed} = latest;
      results.push({phase:dispatch.phase, reason:dispatch.reason, blocked, audit,
                    state:state.state, zero_confirmed, mission:dispatch.mission_id,
                    outcome:dispatch.outcome?.type, segment:dispatch.outcome?.plan.leg.segment_id});
      assert.equal(audit.duplicates, 0);
      assert.equal(audit.unapproved, 0);
      assert.equal(zero_confirmed, true);
    };
    await page.goto(url);
    await click("claim");
    for (const name of ["direct", "cancelled"]) {
      await click("open");
      await click("auto");
      await page.locator("#target:enabled").selectOption("stop-B");
      await click("preview");
      await click("approve");
      await click("start");
      if (name === "cancelled") {
        await wait("state", "AUTO_ACTIVE");
        await click("stop");
        await wait("phase", "임무 취소");
        await wait("zero", "0 출력 확인");
      } else {
        await wait("phase", "목적지 도착 확인");
      }
      await capture(name);
      await click("end");
      await wait("run", "—");
      await page.waitForSelector("#open:enabled");
    }
    assert.equal(latest.audit.missions, 2);
    const initial = latest.audit.nonzero;
    assert.ok(initial > 0);
    await click("open");
    await click("auto");
    await page.locator("#target:enabled").selectOption("stop-X");
    await click("preview");
    await wait("detail", "연결이 없습니다");
    await capture("unreachable");
    await page.locator("#target:enabled").selectOption("stop-B");
    await page.locator("#preview").dblclick();
    await wait("route", "JB");
    await page.locator("#approve").dblclick();
    await wait("phase", "승인 완료");
    assert.equal(latest.audit.nonzero, initial);
    await page.check("#obstacle");
    await page.locator("#start").dblclick();
    await wait("phase", "대안 경로");
    await wait("route", "JK → KB");
    await capture("alternative");
    assert.deepEqual(latest.blocked, ["JB"]);
    assert.equal(latest.audit.missions, 3);
    await click("reset");
    for (const phase of ["중간 정차 완료", "목적지 도착 확인"]) {
      await click("auto");
      await click("preview");
      await click("approve");
      await click("start");
      await wait("phase", phase);
      await capture(phase.includes("중간") ? "intermediate" : "arrival");
    }
    assert.equal(latest.audit.missions, 5);
    assert.equal(latest.position, "B");
    assert.ok(latest.audit.nonzero > 0);
    await click("end");
    await wait("run", "—");
    await page.waitForSelector("#open:enabled");
    assert.deepEqual(errors, []);
    fs.writeFileSync(path.join(dir, "browser.json"), JSON.stringify(results, null, 2));
    console.log(JSON.stringify(results));
  } catch (err) {
    console.error(await page.locator("body").innerText());
    throw err;
  } finally {
    await browser.close();
  }
}
main().catch(err => {console.error(err); process.exitCode = 1;});
