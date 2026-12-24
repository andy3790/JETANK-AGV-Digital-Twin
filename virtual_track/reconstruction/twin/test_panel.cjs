// Real PC HTTP, actual 7C synthetic Panel. Delay only the reply to the browser.
const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const path=require('node:path');
const [origin,out]=process.argv.slice(2);

(async()=>{
  const browser=await chromium.launch({channel:'chrome',headless:true,args:['--enable-unsafe-swiftshader']});
  try {
    const page=await browser.newPage({viewport:{width:1280,height:800}});
    page.setDefaultTimeout(8000);
    const shot=name=>page.screenshot({path:path.join(out,name+'.png')});
    const errors=[], writes=[];
    page.on('pageerror',e=>errors.push(String(e)));
    page.on('request',r=>{if (r.method()==='POST') writes.push(new URL(r.url()).pathname)});
    await page.goto(origin);
    await page.getByText('7C 모의 요청 연결').waitFor();
    assert.match(await page.textContent('#renderer'),/Three.js · WebGL2/);
    assert.equal(await page.textContent('#source'),'synthetic');
    await page.getByText('area-B / stop-B').click();
    assert.match(await page.textContent('#preview'),/stop-B/);
    await shot('selection');
    assert.deepEqual(writes,[]);

    let accepted, release;
    const reached=new Promise(resolve=>{accepted=resolve});
    const delay=new Promise(resolve=>{release=resolve});
    await page.route('**/request',async route=>{
      const response=await route.fetch();
      accepted(response.status());
      await delay;
      await route.fulfill({response});
    });
    const reply=page.waitForResponse(origin+'/request');
    await page.click('#send');
    assert.equal(await reached,200);
    const pattern='**/snapshot?*';
    await page.route(pattern,route=>route.abort());
    await page.getByText('조회 끊김 · 상태 미확인').waitFor();
    assert.equal(await page.textContent('#result'),'');
    await page.unroute(pattern);
    await page.getByText('7C 모의 요청 연결').waitFor();
    release();
    assert.equal((await reply).status(),200);
    await page.waitForResponse(r=>r.url().includes('/snapshot?'));
    await shot('recovered');
    assert.equal(await page.textContent('#result'),'');
    assert.ok(await page.isDisabled('#send'));
    assert.equal(await page.locator('#stops .active').count(),0);
    assert.deepEqual(writes,['/request']);
    assert.deepEqual(errors,[]);
  } finally {await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
