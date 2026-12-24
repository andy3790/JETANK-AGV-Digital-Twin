# SPDX-License-Identifier: GPL-3.0-or-later
"""Immutable scene snapshots and their background render worker.

Run worker with Blender -b snapshot.blend --python preview_jobs.py -- job.json.
No scene reconstruction: manually moved obstacles/materials/lights are preserved.
"""
import datetime
import hashlib
import json
import sys
import time
import traceback
from pathlib import Path

ROOT=Path(__file__).resolve().parent
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))


def scene_state(scene):
    objects=[]
    for obj in sorted(scene.objects,key=lambda o:o.name):
        objects.append({'name':obj.name,'type':obj.type,'matrix':[round(float(v),6) for row in obj.matrix_world for v in row],
                        'hide_render':bool(obj.hide_render),'dimensions':[round(float(v),6) for v in obj.dimensions]})
    return {'objects':objects,'camera':scene.camera.name,'config':scene.get('pjt8_config_json',''),
            'frame':scene.get('pjt8_frame_json','')}


def state_hash(state):
    return hashlib.sha256(json.dumps(state,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def worker(job_path):
    import bpy
    import numpy as np
    from camera_effects import jpeg_preview
    from renderer import render_sensor_rgb, capture, read_rgb
    from collect import write_json,write_camera_profile,snapshot_assets,summarize,create_gallery
    job_path=Path(job_path).resolve();folder=job_path.parent
    job=json.loads(job_path.read_text(encoding='utf-8'))
    started=time.perf_counter();output=None
    try:
        scene=bpy.data.scenes[job['scene_name']]
        bpy.context.window.scene=scene
        bpy.context.view_layer.update()
        actual=scene_state(scene)
        actual_hash=state_hash(actual)
        if actual_hash!=job['state_hash']:
            write_json(folder/'unexpected_state.json',actual)
            raise ValueError('Snapshot scene state differs from the requested state')
        config=json.loads(scene['pjt8_config_json']);frame=json.loads(scene['pjt8_frame_json'])
        if job['kind']=='precision':
            clean,rgb,model=render_sensor_rgb(scene,frame,config,scratch=str(folder))
            jpeg_status='JPEG OFF (compression omitted)'
            if job['jpeg'] and config['image'].get('format')=='JPEG':rgb,jpeg_status=jpeg_preview(rgb,config['jpeg'],folder)
            result={'kind':'precision','model':model,'jpeg_status':jpeg_status}
        elif job['kind']=='capture':
            output=Path(job['output']).resolve()
            output.mkdir(parents=True,exist_ok=False)
            stamp=output.name
            write_json(output/'manifest.json',{'schema_version':1,'status':'running','requested_count':1,'source':'manual immutable Blender snapshot'})
            record=capture(output,'frame_000000',frame,config,'train',True,True)
            record.update(scenario='manual',group_id=stamp,capture_snapshot_hash=actual_hash)
            (output/'labels.jsonl').write_text(json.dumps(record,ensure_ascii=False)+'\n',encoding='utf-8')
            write_json(output/'config.json',config);write_camera_profile(output,config);snapshot_assets(output,config)
            write_json(output/'layouts.json',{stamp:frame['layout']})
            write_json(output/'manifest.json',{'schema_version':1,'status':'complete','requested_count':1,'summary':summarize([record]),
                       'config':config,'source':'manual immutable Blender snapshot','snapshot_hash':actual_hash,
                       'created_at':datetime.datetime.now(datetime.timezone.utc).isoformat()})
            create_gallery(output,[record])
            rgb=np.clip(np.round(read_rgb(output/record['files']['image'])*255),0,255).astype(np.uint8)
            result={'kind':'capture','output':str(output),'record':record,'jpeg_status':'Saved image decoded (same dataset JPEG)'}
        else:raise ValueError('Unsupported snapshot job')
        np.save(folder/'result.npy',rgb,allow_pickle=False)
        result.update(status='complete',state_hash=actual_hash,seconds=time.perf_counter()-started,blender=bpy.app.version_string)
        write_json(folder/'result.json',result)
    except Exception as exc:
        if output is not None and output.exists():
            write_json(output/'manifest.json',{'schema_version':1,'status':'interrupted','requested_count':1,'error':str(exc)})
        write_json(folder/'result.json',{'status':'error','error':str(exc),'traceback':traceback.format_exc(),'seconds':time.perf_counter()-started})
        raise


if __name__=='__main__':
    worker(sys.argv[sys.argv.index('--')+1])
