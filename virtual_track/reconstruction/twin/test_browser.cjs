const {chromium}=require('playwright');
const fs=require('node:fs');
const path=require('node:path');
const assert=require('node:assert/strict');
const [url,out,renderer]=process.argv.slice(2);

(async()=>{
  const browser=await chromium.launch({channel:'chrome',headless:true,args:['--enable-unsafe-swiftshader']});
  try {
    const page=await browser.newPage({viewport:{width:1280,height:800}});
    const errors=[],writes=[];
    page.on('pageerror',e=>{errors.push(String(e));console.error(e)});
    page.on('request',r=>{if (r.method()==='POST') writes.push(new URL(r.url()).pathname)});
    page.setDefaultTimeout(15000);
    await page.goto(url);
    await page.waitForFunction(()=>document.querySelector('#map').dataset.frame==='null');
    assert.match(await page.textContent('#renderer'),new RegExp(renderer));
    assert.equal(await page.textContent('#count'),'0');
    const shot=name=>page.screenshot({path:path.join(out,name+'.png')});
    await shot('empty');
    const results={browser:browser.version(),renderer,viewport:'1280x800'};
    if (renderer==='Three.js') {
      results.gl=await page.evaluate(()=>{
        const gl=document.querySelector('#map').getContext('webgl2');
        const ext=gl.getExtension('WEBGL_debug_renderer_info');
        return {version:gl.getParameter(gl.VERSION),
          renderer:gl.getParameter(ext?ext.UNMASKED_RENDERER_WEBGL:gl.RENDERER)};
      });
      assert.match(results.gl.version,/WebGL 2/);
    }
    for (const mode of ['replay','double']) {
      await page.click('#'+mode);
      await page.waitForFunction(m=>document.querySelector('#'+m).classList.contains('active') &&
        Number(document.querySelector('#map').dataset.frame)>=3,mode);
      results[mode]=await page.evaluate(async()=>{
        const samples=[],el=document.querySelector('#map');
        const pixels=()=>Number(document.querySelector('#count').textContent.replace(/\D/g,''));
        const start=performance.now(),initial=pixels();
        let previous;
        while(performance.now()-start<5000) {
          await new Promise(requestAnimationFrame);
          if (el.dataset.frame!==previous) {
            previous=el.dataset.frame;
            samples.push([performance.now(),Number(previous)]);
          }
        }
        const gaps=samples.slice(1).map(([ms],i)=>ms-samples[i][0]).sort((a,b)=>a-b);
        return {initial,end:pixels(),updates:samples.length,
          hz:gaps.length*1000/(samples.at(-1)[0]-samples[0][0]),
          p95_ms:gaps[Math.ceil(gaps.length*.95)-1],first:samples[0][1],last:samples.at(-1)[1]};
      });
      console.log(mode,results[mode]);
      assert.ok(results[mode].end>results[mode].initial && results[mode].updates>3);
      await shot(mode);
    }
    await page.click('#live');
    await page.getByText('area-B / stop-B').click();
    assert.match(await page.textContent('#preview'),/stop-B/);
    assert.ok(await page.isDisabled('#send'));
    assert.match(await page.textContent('#edges'),/JB.*차단/);
    assert.match(await page.textContent('#edges'),/AJ → JK → KB/);
    await shot('graph');
    await page.waitForFunction(()=>document.querySelector('#status').textContent.includes('연결 끊김'));
    assert.match(await page.textContent('#status'),/상위/);
    assert.match(await page.textContent('#pose'),/미확인/);
    assert.doesNotMatch(await page.textContent('#preview'),/stop-B/);
    assert.ok(await page.isDisabled('#send'));
    await shot('upstream');
    assert.deepEqual(writes,['/source','/source','/source']);
    await page.click('#live');
    await page.getByText('저신뢰 · 누적 정지').waitFor();
    assert.equal(await page.textContent('#count'),'0');
    assert.ok(await page.isDisabled('#send'));
    await shot('weak');
    await page.click('#live');
    await page.getByText('7C 모의 요청 연결').waitFor();
    const countRequests=()=>writes.filter(x=>x==='/request').length;
    async function outage(kind) {
      const prev=await page.textContent('#confirmed');
      const before=await page.request.get(url+'snapshot').then(r=>r.json());
      const pattern='**/snapshot?*';
      let release;
      const held=new Promise(resolve=>{release=resolve});
      await page.route(pattern,async route=>{
        if (kind==='timeout') await held;
        await route.abort().catch(()=>{});
      });
      await page.waitForFunction(()=>document.querySelector('#status').textContent.includes('끊김'));
      const lost=await page.evaluate(()=>Object.fromEntries(
        ['confidence','pose','connection','preview','result','status','confirmed']
          .map(id=>[id,document.getElementById(id).textContent])));
      console.log(kind,lost);
      await shot(kind);
      await page.waitForTimeout(100);
      const serverState=await page.request.get(url+'snapshot').then(r=>r.json());
      assert.ok(serverState.online && serverState.frame>before.frame);
      assert.equal(lost.confirmed,prev);
      assert.equal(lost.confidence,'위치 신뢰도 —');
      assert.match(lost.pose,/미확인/);
      assert.doesNotMatch(lost.connection,/요청 연결/);
      assert.match(lost.status,/조회/);
      assert.doesNotMatch(lost.preview,/stop-B/);
      assert.equal(lost.result,'');
      assert.equal(await page.locator('#camera').getAttribute('src'),null);
      assert.equal(await page.textContent('#frame'),'—');
      assert.ok(await page.isDisabled('#send'));
      release();
      await page.unroute(pattern);
      await page.waitForFunction(()=>document.querySelector('#status').textContent==='관측 중');
      const restored=await page.request.get(url+'snapshot').then(r=>r.json());
      assert.deepEqual(restored.context,before.context);
      assert.ok(await page.isDisabled('#send'));
      assert.equal(await page.locator('#stops .active').count(),0);
    }
    for (const kind of ['abort','timeout']) {
      await page.getByText('area-B / stop-B').click();
      assert.ok(await page.isEnabled('#send'));
      await outage(kind);
      assert.equal(countRequests(),0);
    }
    await page.getByText('area-B / stop-B').click();
    assert.equal(writes.filter(x=>x==='/request').length,0);
    await page.click('#send');
    await page.getByText('stop-B 제안 접수 · 미승인').waitFor();
    await shot('intent');
    await outage('after-accept');
    assert.equal(await page.textContent('#result'),'');
    assert.equal(writes.filter(x=>x==='/request').length,1);
    assert.deepEqual(errors,[]);
    fs.writeFileSync(path.join(out,'timings.json'),JSON.stringify(results,null,2));
  } finally {await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
