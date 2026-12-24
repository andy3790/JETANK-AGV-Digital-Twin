// No npm/browser dependencies: exercise the real page's event handlers/export logic.
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const filename = process.argv[2] || path.join(__dirname, '../templates/annotator.html');
const html = fs.readFileSync(filename, 'utf8');
const fixture = {contract_hash:'fixture',contract:{route_id:'outer',robot:{length_m:.26,width_m:.2,status:'estimated',clearance_margin_m:.025},paths:{distance_m:.3,turn_deg:60},waypoint_distances_m:[.18,.27,.36]},frames:[0,1].map(i=>({image:'data:image/jpeg;base64,AA==',row:{id:'id'+i,image_sha256:'sha'+i,source:'real',split:'train',labels:{collision:[null,null,null],waypoint_visible:[null,null,null],road_visible:null}}}))};
const embedded = html.match(/<script id="payload" type="application\/json">([\s\S]*?)<\/script>/)[1];
const payload = embedded === '__JETANK_DATA__' ? fixture : JSON.parse(embedded);
const elements = new Map();
class Element {
  constructor(tag='div'){this.tag=tag;this.children=[];this.value='';this.textContent='';this.files=[];}
  set id(value){this._id=value;elements.set(value,this);}
  get id(){return this._id;}
  append(value){this.children.push(value);}
  click(){if(this.onclick)return this.onclick();}
  getContext(){return new Proxy({}, {get:(obj,key)=>obj[key]||(()=>{}),set:(obj,key,value)=>(obj[key]=value,true)});}
  getBoundingClientRect(){return {left:0,top:0,width:448,height:448};}
}
const document={getElementById(id){if(!elements.has(id)){const e=new Element();e.id=id;}return elements.get(id);},createElement(tag){return new Element(tag);}};
document.getElementById('payload').textContent=JSON.stringify(payload);
class FakeImage {constructor(){this.complete=false;this.naturalWidth=0;}set src(value){this._src=value;this.complete=true;this.naturalWidth=224;if(this.onload)this.onload();}}
let downloads=0;
const context=vm.createContext({document,Image:FakeImage,window:{addEventListener(){}},Blob,URL:{createObjectURL(){downloads++;return 'blob:test';},revokeObjectURL(){}},setTimeout:fn=>fn(),console});
const source=html.match(/<script>\s*([\s\S]*?)<\/script>/)[1];
vm.runInContext(source,context,{filename});
const evaluate=code=>vm.runInContext(code,context);
(async()=>{
  assert.equal(evaluate('index'),0);
  assert.equal(evaluate('dirty.size'),0);
  document.getElementById('waypoints').children[2].click();
  document.getElementById('image').onclick({clientX:224,clientY:224});
  assert.equal(evaluate('current().waypoint_visible[1]'),true);
  assert.equal(evaluate('current().road_visible'),true);
  assert.equal(evaluate('JSON.stringify(current().waypoint_uv_px[1])'),'[112,112]');
  document.getElementById('c2').value='2';document.getElementById('c2').onchange();
  assert.equal(evaluate('current().collision[2]'),2);
  const exported=JSON.parse(evaluate('JSON.stringify(exportData())'));
  assert.equal(exported.annotations.length,1);
  assert.equal(exported.annotations[0].id,payload.frames[0].row.id);
  document.getElementById('export').click();assert.equal(downloads,1);
  document.getElementById('next').click();assert.equal(evaluate('index'),1);
  document.getElementById('restore').files=[{text:async()=>JSON.stringify(exported)}];
  await document.getElementById('restore').onchange();
  document.getElementById('prev').click();assert.equal(evaluate('current().collision[2]'),2);
  document.getElementById('clear').click();assert.equal(evaluate('current().waypoint_uv_px[1]'),null);
  assert.equal(evaluate('current().waypoint_visible[1]'),null);
  console.log('PASS annotation select/click/visibility/navigation/export/backup restore/clear: '+filename);
})().catch(error=>{console.error(error);process.exitCode=1;});
