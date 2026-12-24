import {scene} from './scene.js';

const el=id=>document.getElementById(id);
const put=(id,v)=>el(id).textContent=v??'—';
const messages={empty:'입력 대기',mapped:'관측 중',low_confidence:'저신뢰 · 누적 정지',
  disconnected:'상위 연결 끊김 · 상태 미확인',query_failed:'조회 끊김 · 상태 미확인',
  old_graph:'이전 지도 · 누적 정지',old_plan:'이전 계획 · 누적 정지',video_timeout:'영상 만료 · 누적 정지',
  stale_frame:'지연 · 누적 정지',missing_frame:'영상 누락',late_frame:'과거 프레임',
  no_run:'작업 대기',input_error:'입력 오류',map_mismatch:'지도 불일치',outside_map:'지도 밖'};
const labels={blocked:'차단',available:'확인',candidate:'후보',ambiguous:'모호'};
let view, current, selected, version=-1, context, lastNav, switching=false;
let epoch=0, pending=false;
const post=async (url,body)=>{
  const res=await fetch(url,{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify(body), signal:AbortSignal.timeout(1800)});
  if (!res.ok) throw Error('request');
};
function select(stop) {
  if (stop && (!current?.online || pending || switching)) return;
  selected=stop;
  put('preview',stop?'요청 미리보기 · '+stop:'확인된 정차점을 선택하세요.');
  for (const b of el('stops').children) b.classList.toggle('active',b.dataset.stop===stop);
  el('send').disabled=!(current?.enabled && selected && !pending);
}
function stale() {
  version=-1;
  if (!current) {
    put('status',messages.query_failed);
    return;
  }
  const lost={...current,status:'query_failed',context:[],online:false,enabled:false,
    bridge:false,robot:null,camera:null,nav:null};
  display(lost);
  view.update(lost);
}
function display(s) {
  const id=JSON.stringify(s.context);
  if (id!==context || !s.online || (current?.bridge && !s.bridge)) {
    epoch++;
    pending=false;
    selected=null;
    put('result','');
    context=id;
  }
  current=s;
  for (const mode of ['replay','double','live']) {
    el(mode).classList.toggle('active',mode===s.mode);
    el(mode).disabled=mode!=='live'&&!s.recording;
  }
  put('status',messages[s.status]||'누적 정지 · '+s.status);
  el('status').classList.toggle('alert',!['empty','mapped'].includes(s.status));
  put('count',s.info.observed_pixels.toLocaleString());
  el('empty').hidden=!!s.info.observed_pixels;
  put('frame',s.online?s.frame:null); put('gaps',s.gaps);
  put('confidence','위치 신뢰도 '+(s.robot?s.info.confidence.toFixed(2):'—'));
  put('pose',s.robot?'추정 · '+s.info.pose_source+' / '+s.robot[2].toFixed(2)+' rad':'현재 위치 미확인');
  put('control',s.online?s.state.state+(s.mode==='live'&&s.zero?' · 0 출력 확인':''):'상태 · 정지 미확인');
  put('run',s.online?s.state.run_id:null);
  put('scope',s.online?[s.state.environment_id,s.state.map_version].map(x=>x||'—').join(' / '):null);
  put('mission',s.online?s.state.mission_id:null); put('confirmed',s.confirmed);
  el('camera').hidden=!s.camera;
  if (s.camera) el('camera').src='data:image/jpeg;base64,'+s.camera;
  else el('camera').removeAttribute('src');
  put('connection',!s.online?'7C 연결 미확인':s.bridge?
    (s.simulation?'7C 모의 요청 연결':'7C 요청 연결'):'7C 미연결 · 미리보기');
  put('source',s.nav?.source||'그래프 미수신');
  const nav=JSON.stringify(s.nav);
  if (lastNav!==nav) {
    lastNav=nav;
    const edges=s.nav?.edges||[];
    put('edges',edges.length?'':'수신된 구간 없음');
    for (const e of edges) {
      const line=document.createElement('div');
      line.textContent=e.id+' · '+e.start+' → '+e.end+' · '+e.direction+' · '+labels[e.status];
      if (e.status==='blocked') line.className='alert';
      el('edges').append(line);
    }
    if (s.nav?.route.length) el('edges').append('예정 · '+s.nav.route.join(' → '));
    put('stops','');
    for (const n of s.nav?.stops||[]) {
      const button=document.createElement('button');
      button.textContent=n.area+' / '+n.stop;
      button.dataset.stop=n.stop;
      button.onclick=()=>select(n.stop);
      el('stops').append(button);
    }
    if (!s.nav?.stops.some(n=>n.stop===selected)) selected=null;
  }
  select(selected);
}
el('send').onclick=async()=>{
  if (!selected||!current.enabled||pending||switching) return;
  const stop=selected, ctx=current.context, token=epoch;
  pending=true;
  put('result','접수 확인 중');
  select(null);
  try {
    await post('/request',{stop,context:ctx});
    if (token===epoch) put('result',stop+' 제안 접수 · 미승인');
  } catch {
    if (token===epoch) put('result','요청 미확인 · RPi에서 확인하세요.');
  } finally {
    if (token===epoch) pending=false;
  }
};
for (const mode of ['replay','double','live']) el(mode).onclick=async()=>{
  if (switching) return;
  switching=true;
  select(null); stale();
  try {await post('/source',{mode}); view.zoom(0)}
  catch {put('result','입력 전환 실패')}
  finally {switching=false}
};
for (const [id,f] of [['plus',1.35],['minus',1/1.35],['home',0]]) el(id).onclick=()=>view.zoom(f);

async function poll() {
  const start=epoch;
  try {
    const response=await fetch('/snapshot?'+version,{signal:AbortSignal.timeout(500)});
    if (!response.ok) throw Error('snapshot');
    const s=await response.json();
    if (start!==epoch || switching) return;
    if (!s.online) s.nav=null;
    if (!view) {
      view=await scene(el('map'),s.three,select);
      put('renderer',view.name+' · 2.4 W');
    }
    if (!switching && (s.version!==version || s.status!==current?.status || s.online!==current?.online)) {
      await view.update(s);
      if (start!==epoch || switching) return;
      display(s);
      version=s.version;
      el('map').dataset.frame=String(s.frame);
    }
  } catch (err) {
    stale();
    if (!view) put('renderer','렌더러 오류 · Three.js 경로와 WebGL2 확인');
  } finally {setTimeout(poll,40)}
}
poll();
