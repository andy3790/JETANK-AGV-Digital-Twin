# SPDX-License-Identifier: GPL-3.0-or-later
"""Run with Blender: blender -b --factory-startup --python collect.py -- collect ..."""
from __future__ import annotations

import argparse
import collections
import csv
import datetime
import html
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0,str(PROJECT))

import bpy
from cycles_runtime import CHOICES, runtime
from geometry import load_config, sample_layout, sample_frame, initial_pose_clear
from renderer import build_scene, capture, save_overview, setup_viewport, pack_references, actual_pose_and_obstacles, SEMANTICS


def write_json(path, value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding="utf-8")


def write_camera_profile(output,config):
    if config['image'].get('format')!='JPEG': return
    reference=json.loads((PROJECT/config['jpeg']['reference_profile']).read_text(encoding='utf-8'))
    write_json(Path(output)/'camera_profile.json',{'camera':config['camera'],'response':config['camera_response'],
               'jpeg_settings':config['jpeg'],'reference_encoding':reference['jpeg'],
               'reference_count':reference['reference_count'],
               'status':'JPEG contract measured; lens, mounting pose and ISP response approximated'})


def snapshot_assets(output,config):
    """Freeze the textures and centreline that generated these labels."""
    a=config.get('appearance',{})
    if a.get('mode')!='photo_textured':return
    paths=[a[k] for k in ('mat_albedo','mat_relief','mat_semantic','carpet_albedo')]
    paths+=[config['track']['path_file'],'assets/provenance.json']
    entries=[]
    for relative in paths:
        source=PROJECT/relative;destination=(Path(output)/relative).resolve()
        if not destination.is_relative_to(Path(output).resolve()):
            raise ValueError('Asset snapshots require project-relative paths: '+str(relative))
        destination.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source,destination)
        entries.append({'path':relative,'sha256':hashlib.sha256(source.read_bytes()).hexdigest()})
    write_json(Path(output)/'asset_manifest.json',{'assets':entries,'meaning':'Exact material/semantic/route inputs; paths are project-relative.'})


def create_gallery(output, records):
    # Embedded metadata works directly from file://; there is no server, CDN or network dependency.
    items = [{k:r.get(k) for k in ("id","scenario","split","route_id","road_visible","blocked","off_track","files","targets","free_paths","cross_track_error_m","heading_error_rad")} for r in records]
    payload = json.dumps(items,ensure_ascii=False).replace("</","<\\/")
    page = '''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>PJT8 · Virtual Track Dataset</title><style>
:root{color-scheme:dark;font-family:Segoe UI,Malgun Gothic,sans-serif;background:#10181c;color:#e5ecec}*{box-sizing:border-box}body{margin:0}header{padding:32px 5vw 22px;border-bottom:1px solid #314145}h1{font-size:27px;margin:8px 0}p{color:#b3c3c5;line-height:1.7;margin:7px 0}.eyebrow{font-size:12px;letter-spacing:3px;color:#71d6ae}main{max-width:1400px;margin:auto;padding:26px 4vw}.toolbar{display:flex;gap:14px;flex-wrap:wrap;margin:12px 0 24px}select,button{background:#203137;border:1px solid #46606a;color:#e9f3f2;border-radius:8px;padding:10px;font-size:14px}label{display:flex;align-items:center;gap:7px}.inspector{display:grid;grid-template-columns:minmax(280px,1fr) minmax(260px,1fr);gap:24px;background:#18272c;padding:24px;border-radius:14px}.view{position:relative;width:100%;max-width:448px;margin:auto;aspect-ratio:1}canvas{width:100%;height:100%;border-radius:8px;image-rendering:auto}pre{font-size:12px;white-space:pre-wrap;overflow:auto;max-height:380px;color:#bcd2d3}#grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:14px;margin-top:26px}.card{background:#1b2b30;text-align:left;padding:8px;cursor:pointer}.card img{width:100%;border-radius:5px}.card strong{display:block;font-size:12px;margin:8px 0}.card span{font-size:11px;color:#b3c3c5}.legend{font-size:12px;line-height:1.9;color:#b7c9ca}a{color:#7edfc0}.pill{background:#284b44;color:#9fefd3;padding:5px 9px;border-radius:20px;font-size:12px}@media(max-width:650px){.inspector{grid-template-columns:1fr;padding:15px}}</style>
<header><div class="eyebrow">PJT8 / SYNTHETIC DATA LAB</div><h1>가상 트랙 · 데이터 미리보기</h1><p>사진을 참고한 3D 근사 환경 · 실제 장비로 검증하기 전의 합성 데이터</p><span id="count" class="pill"></span></header>
<main><div class="toolbar"><label>상황 <select id="scenario"><option value="">전체</option></select></label><label>분할 <select id="split"><option value="">전체</option><option>train</option><option>val</option><option>test</option></select></label><label><input id="mask" type="checkbox">도로 마스크</label><label><input id="points" type="checkbox" checked>경로점</label></div>
<div class="inspector"><div><div class="view"><canvas id="canvas"></canvas></div><p class="legend">● 청록: 가까운 목표 · ● 주황: 먼 목표<br>보이고 가려지지 않은 목표만 표시됩니다. 마스크는 검은 물체와 도로를 구분합니다.</p></div><div><h2 id="title"></h2><p id="status"></p><p><a id="original">원본 이미지</a> · <a id="masklink">도로 마스크</a> · <a href="labels.jsonl">전체 라벨</a> · <a href="manifest.json">생성 설정</a></p><pre id="details"></pre></div></div><div id="grid"></div>
<p>좌/직진/우 통행 라벨은 정해진 거리의 차체 이동 궤적에 대한 충돌 검사 결과입니다. 실제 로봇의 안전한 조작 명령을 보장하지 않습니다.</p></main>
<script>const data=__DATA__;let selected=data[0];const $=id=>document.getElementById(id);let version=0;
for(const s of [...new Set(data.map(d=>d.scenario))]){const o=document.createElement('option');o.textContent=s;$('scenario').append(o)}
function load(path){return new Promise((resolve,reject)=>{const img=new Image();img.onload=()=>resolve(img);img.onerror=reject;img.src=path})}
async function show(d){selected=d;const current=++version;$('title').textContent=d.id+' / '+d.scenario;$('status').textContent=`${d.split} · 길 ${d.road_visible?'보임':'없음'} · 정면 ${d.blocked?'막힘':'통과 가능'} · 차체 ${d.off_track?'경로 이탈':'경로 근처'}`;$('details').textContent=JSON.stringify(d,null,2);$('original').href=d.files.image;$('masklink').href=d.files.track_mask;const img=await load($('mask').checked?d.files.track_mask:d.files.image);if(current!==version)return;const c=$('canvas');c.width=img.width;c.height=img.height;const ctx=c.getContext('2d');ctx.drawImage(img,0,0);if($('points').checked){for(const [name,color] of [['near','#46f3c1'],['far','#ffbc62']]){const t=d.targets[name];if(!t.visible)continue;ctx.strokeStyle='#102025';ctx.lineWidth=1;ctx.fillStyle=color;ctx.beginPath();ctx.arc(t.uv_px[0],t.uv_px[1],4,0,Math.PI*2);ctx.fill();ctx.stroke()}}}
function filter(){const rows=data.filter(d=>(!$('scenario').value||d.scenario===$('scenario').value)&&(!$('split').value||d.split===$('split').value));$('count').textContent=`${rows.length} / ${data.length} frames`;$('grid').replaceChildren();for(const d of rows){const b=document.createElement('button');b.className='card';const img=document.createElement('img');img.loading='lazy';img.src=d.files.image;const t=document.createElement('strong');t.textContent=d.scenario;const s=document.createElement('span');s.textContent=d.id+' · '+d.split;b.append(img,t,s);b.onclick=()=>show(d);$('grid').append(b)}if(rows.length)show(rows[0])}
$('scenario').onchange=filter;$('split').onchange=filter;$('mask').onchange=()=>show(selected);$('points').onchange=()=>show(selected);filter();</script></html>'''
    (Path(output)/"index.html").write_text(page.replace("__DATA__",payload),encoding="utf-8")


def summarize(records):
    return {"samples":len(records),"by_scenario":dict(collections.Counter(r["scenario"] for r in records)),
            "by_split":dict(collections.Counter(r["split"] for r in records)),
            "blocked":sum(r["blocked"] for r in records),"road_not_visible":sum(not r["road_visible"] for r in records),
            "off_track":sum(r["off_track"] for r in records),"valid_far_targets":sum(r["targets"]["far"]["visible"] for r in records),
            "legacy_xy":sum(r["legacy_xy"] is not None for r in records)}


def prepare_sample(config,layout,scenario,seed):
    """Reject initial overlaps with both sampled objects and room furniture.

    Keep retry seeds deterministic and store the accepted seed in the frame.
    Manual position edits are not resampled by this function.
    """
    for attempt in range(64):
        accepted_seed=(seed+attempt*104729)%2147483647
        frame=sample_frame(config,layout,scenario,accepted_seed)
        frame['initial_frame_seed']=seed;frame['sampling_attempts']=attempt+1
        build_scene(frame,config)
        pose,obstacles=actual_pose_and_obstacles(bpy.context.scene)
        if initial_pose_clear(pose,obstacles,config,layout['camera']):return frame
    raise RuntimeError('Could not sample a collision-free initial pose for '+scenario)


def run_collection(config, output, count=80, seed=42, legacy=True, depth=True, progress=None, *,
                   frame_sampler=prepare_sample, first_group=0):
    if count < 1 or count > 100000:
        raise ValueError("count must be in 1..100000")
    output = Path(output).resolve()
    # Each run is isolated. Existing datasets are never cleared or overwritten.
    output.mkdir(parents=True,exist_ok=False)
    write_json(output/"config.json",config)
    write_camera_profile(output,config)
    snapshot_assets(output,config)
    records, groups = [],{}
    manifest = {"schema_version":1,"status":"running","created_at":datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "source":"photo-derived synthetic 3D scenes; not a measured digital twin", "seed":seed,"requested_count":count,
                "blender_version":bpy.app.version_string,"semantic_ids":SEMANTICS,"config":config,
                "coordinates":"world metres: +Z up; robot +X forward, +Y left; image origin top-left; pixel centres at n+0.5",
                "depth":"float32 NPY, Euclidean range along camera ray in metres; 0 = no hit within clip_end",
                "target_normalization":"x=2*u/width-1, y=2*v/height-1; null when offscreen or occluded",
                "split_policy":"layout groups are disjoint across train/val/test; variants of a layout stay together",
                "mask_policy":"ray visibility at pixel centres; RGB uses antialiasing, so edge pixels may blend",
                "initial_pose_policy":"reject initial body (5 mm margin) and camera overlap with sampled obstacles and room furniture; deterministic retry seeds",
                "legacy_warning":"synthetic labels only; do not mix val/test into training; existing notebooks randomly resplit and need adapting",
                "limitations":["map and chassis dimensions are photo estimates","fisheye intrinsics and ISP response are uncalibrated approximations","camera capture mode follows upstream defaults until probed on hardware","no measured motor/track slip dynamics","action labels have a finite geometric horizon","same physical map is shared between splits; this is not unseen-map evaluation","branch target depends on route_id; do not train contradictory route-agnostic XY labels","render reproducibility can vary across Blender versions/hardware"]}
    write_json(output/"manifest.json",manifest)
    start = time.perf_counter()
    try:
        with (output/"labels.jsonl").open("w",encoding="utf-8") as handle:
            for i in range(count):
                frame_index = first_group * len(config["scenarios"]) + i
                group = frame_index//len(config["scenarios"])
                scenario = config["scenarios"][i%len(config["scenarios"])]
                layout_seed = (seed*1000003+group*7919) % 2147483647
                frame_seed = (seed*100003+frame_index*15331) % 2147483647
                layout = sample_layout(config,layout_seed)
                split = config["split_cycle"][group%len(config["split_cycle"]) ]
                group_id = "layout_%04d"%group
                if group_id not in groups:
                    groups[group_id] = {"split":split,**layout}
                frame = frame_sampler(config,layout,scenario,frame_seed)
                record = capture(output,"frame_%06d"%frame_index,frame,config,split,legacy,depth)
                record["group_id"] = group_id
                records.append(record)
                handle.write(json.dumps(record,ensure_ascii=False)+"\n")
                handle.flush()
                print("PJT8 %d/%d %s road=%s blocked=%s elapsed=%.1fs"%(i+1,count,scenario,record["road_visible"],record["blocked"],time.perf_counter()-start),flush=True)
                if progress:
                    progress(i+1,count)
        manifest["status"] = "complete"
    except BaseException as exc:
        manifest["status"] = "interrupted"
        manifest["error"] = str(exc)
        raise
    finally:
        if runtime.info:
            manifest["cycles"] = runtime.info
        manifest["summary"] = summarize(records)
        manifest["elapsed_seconds"] = round(time.perf_counter()-start,2)
        write_json(output/"manifest.json",manifest)
        write_json(output/"layouts.json",groups)
        if records:
            create_gallery(output,records)
            with (output/"summary.csv").open("w",encoding="utf-8-sig",newline="") as stream:
                fields = ["id","split","group_id","scenario","road_visible","blocked","off_track","cross_track_error_m","heading_error_rad"]
                writer = csv.DictWriter(stream,fieldnames=fields,extrasaction="ignore")
                writer.writeheader()
                writer.writerows(records)
    print("PJT8_COMPLETE "+json.dumps(manifest["summary"]),flush=True)
    return output


def build_project(config, output, seed=42):
    output = Path(output).resolve()
    output.mkdir(parents=True,exist_ok=True)
    frame = prepare_sample(config,sample_layout(config,seed),"black_distractor",seed+1)
    pack_references(PROJECT)
    setup_viewport(config)
    note = bpy.data.texts.get("START_HERE") or bpy.data.texts.new("START_HERE")
    note.clear()
    note.write("PJT8 square reference map / stock Waveshare JETANK approximation.\nOpen using Open Track.cmd to enable the PJT8 sidebar.\nN sidebar > PJT8: choose scenario, sample, move robot and capture.\nSaved captures use fisheye projection and fixed camera response; viewport is pinhole.\nFor repeatable batches: python launch.py collect --count 800 --seed 42 --output datasets/run_42\nScale, chassis and drive parameters are estimates. See HARDWARE_CAMERA.md and config.json.\n")
    save_overview(output/"overview.png",config)
    scene_path = output/"pjt8_track.blend"
    bpy.context.preferences.filepaths.save_version = 0
    bpy.context.preferences.filepaths.file_preview_type = "NONE"
    bpy.ops.wm.save_as_mainfile(filepath=str(scene_path))
    print("PJT8_SCENE "+str(scene_path),flush=True)


def main():
    argv = sys.argv[sys.argv.index("--")+1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description="PJT8 procedural 3D track and data generator")
    parser.add_argument("--render-backend", choices=CHOICES)
    parser.add_argument("command",choices=["build","collect"])
    parser.add_argument("--config",type=Path,default=PROJECT/"config.json")
    parser.add_argument("--output",type=Path)
    parser.add_argument("--count",type=int,default=80)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--no-legacy",action="store_true")
    parser.add_argument("--no-depth",action="store_true")
    parser.add_argument("--keep-clean",action="store_true",help="Keep distorted RGB before ISP/JPEG for comparison")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    if args.render_backend and args.command == "collect":
        runtime.configure(args.render_backend)
    if args.keep_clean:
        config['image']['keep_clean_rgb']=True
    if args.command == "build":
        build_project(config,args.output or PROJECT/"scene",args.seed)
    else:
        output = args.output or PROJECT/"datasets"/datetime.datetime.now().strftime("run_%Y%m%d_%H%M%S")
        run_collection(config,output,args.count,args.seed,not args.no_legacy,not args.no_depth)


if __name__ == "__main__":
    main()
