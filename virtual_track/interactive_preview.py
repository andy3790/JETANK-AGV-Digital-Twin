# SPDX-License-Identifier: GPL-3.0-or-later
"""Session-local GPU HUD and asynchronous snapshot jobs. No hardware robot access."""
from collections import deque
import atexit
import datetime
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time

import bpy
import blf
import gpu
import numpy as np
from gpu_extras.batch import batch_for_shader
from mathutils import Matrix

from camera_effects import render_geometry,process_camera_rgb,jpeg_preview,clear_projection_cache
from renderer import camera_model,actual_pose_and_obstacles
from geometry import collides
from drive_model import KeyboardDrive,KEY_ACTIONS
from preview_jobs import scene_state,state_hash

ROOT=Path(__file__).resolve().parent
SCRATCH=ROOT/'.preview_temp'
NAMESPACE='pjt8_live_session_v1'


def foreground_this_process():
    """Read-only Windows focus check; also cleared by WINDOW_DEACTIVATE events."""
    if os.name!='nt':return True
    import ctypes
    ctypes.windll.user32.GetForegroundWindow.restype=ctypes.c_void_p
    ctypes.windll.user32.GetWindowThreadProcessId.argtypes=[ctypes.c_void_p,ctypes.POINTER(ctypes.c_ulong)]
    pid=ctypes.c_ulong()
    ctypes.windll.user32.GetWindowThreadProcessId(ctypes.windll.user32.GetForegroundWindow(),ctypes.byref(pid))
    return pid.value==os.getpid()


def remove_scratch(temp):
    if temp is None:return
    path=Path(temp.name).resolve()
    if path.parent!=SCRATCH.resolve() or not path.name.startswith(('live_','job_')):
        raise RuntimeError('Refusing to remove an unexpected preview scratch directory')
    temp.cleanup()


def projection_matrix(model,camera):
    f=model['render_fx'];w=model['render_width'];h=model['render_height']
    near,far=camera.data.clip_start,camera.data.clip_end
    return Matrix(((2*f/w,0,0,0),(0,2*f/h,0,0),(0,0,-(far+near)/(far-near),-2*far*near/(far-near)),(0,0,-1,0)))


def settings(scene):
    return json.loads(scene['pjt8_config_json']),json.loads(scene['pjt8_frame_json'])


def inside_viewport(area,x,y):
    def contains(region):return region.x<=x<region.x+region.width and region.y<=y<region.y+region.height
    window_region=next((r for r in area.regions if r.type=='WINDOW'),None)
    if window_region is None or not contains(window_region):return False
    # Blender's overlapping sidebar lies INSIDE the WINDOW region rectangle.
    # Explicitly exclude it so editing a speed field does not steer the robot.
    return not any(r.type in ('UI','TOOLS','HEADER','TOOL_HEADER','HUD') and contains(r) for r in area.regions)


def text_at(text,x,y,size=13,color=(.9,.95,1,1)):
    blf.position(0,x,y,0);blf.size(0,size);blf.color(0,*color);blf.draw(0,str(text))


def draw_rect(x,y,w,h,color):
    shader=gpu.shader.from_builtin('UNIFORM_COLOR')
    batch=batch_for_shader(shader,'TRI_FAN',{'pos':[(x,y),(x+w,y),(x+w,y+h),(x,y+h)]})
    shader.bind();shader.uniform_float('color',color);batch.draw(shader)


def texture_from_rgb(rgb):
    # Raw display-encoded bytes; POST_PIXEL UI draw does not reapply the scene view transform.
    rgba=np.concatenate((rgb[::-1],np.full((*rgb.shape[:2],1),255,np.uint8)),axis=2)
    texture=gpu.types.GPUTexture((rgb.shape[1],rgb.shape[0]),format='RGBA8',data=gpu.types.Buffer('FLOAT',rgba.size,(rgba.astype(np.float32)/255).reshape(-1)))
    texture.filter_mode(False)
    return texture


def draw_texture(texture,x,y,size):
    shader=gpu.shader.from_builtin('IMAGE')
    batch=batch_for_shader(shader,'TRI_FAN',{'pos':[(x,y),(x+size,y),(x+size,y+size),(x,y+size)],
                                          'texCoord':[(0,0),(1,0),(1,1),(0,1)]})
    shader.bind();shader.uniform_sampler('image',texture);batch.draw(shader)


class PreviewSession:
    def __init__(self):
        self.preview=False;self.area=None;self.window=None;self.scene=None
        self.offscreen=None;self.offscreen_size=None;self.draw_handle=None;self.timer=None
        self.scratch=None;self.in_draw=False;self.requested=False;self.last_request=0.;self.last_frame_started=0.;self.pending_job=None;self.job=None
        self.live_rgb=None;self.live_texture=None;self.paired_fast=None;self.paired_texture=None;self.precision_rgb=None;self.precision_texture=None
        self.driver=None;self.autonomy=None;self.home=None;self.home_seed=None
        self.frames=deque(maxlen=90);self.latencies=deque(maxlen=90);self.render_ms=0.;self.revision=0;self.changed_at=None
        self.jpeg_status='';self.last_result=None;self.metrics={};self.errors=0
        self.frame_serial=0;self.presented_serial=0;self.sample_changed_at=0.;self.frame_ready_at=0.
        self._depsgraph=self.changed;self._load=self.before_load

    def ensure_handlers(self):
        atexit.unregister(self.before_exit);atexit.register(self.before_exit)
        for collection,handler in ((bpy.app.handlers.depsgraph_update_post,self._depsgraph),(bpy.app.handlers.load_pre,self._load)):
            if handler not in collection:collection.append(handler)

    def detach_handlers(self):
        atexit.unregister(self.before_exit)
        for collection,handler in ((bpy.app.handlers.depsgraph_update_post,self._depsgraph),(bpy.app.handlers.load_pre,self._load)):
            if handler in collection:collection.remove(handler)

    def changed(self,scene,depsgraph):
        if self.in_draw or scene!=self.scene:return
        if not any(isinstance(update.id,(bpy.types.Object,bpy.types.Mesh,bpy.types.Material,bpy.types.Light,bpy.types.Camera,bpy.types.World)) for update in depsgraph.updates):return
        self.revision+=1;self.changed_at=time.perf_counter()

    def before_load(self,*args):self.shutdown()

    def before_exit(self):
        # GPU/context destruction belongs to Blender at process exit. Only reap
        # our child process and temporary files here; no late RNA access.
        try:
            if self.autonomy:self.autonomy.finish('application_exit',update_ui=False)
            self.cancel_job();remove_scratch(self.scratch);self.scratch=None
        except Exception:pass

    def bind(self,context):
        self.ensure_handlers()
        scene=context.scene
        if 'Jetank_Rig' not in scene.objects:raise ValueError('새 장면 만들기를 먼저 실행하세요.')
        if self.scene!=scene:
            self.home=None;self.home_seed=None
        self.scene=scene;self.window=context.window
        if context.area and context.area.type=='VIEW_3D':self.area=context.area
        if self.area is None:
            self.area=next((a for a in context.screen.areas if a.type=='VIEW_3D'),None)
        if self.area is None:raise ValueError('3D View 영역이 필요합니다.')
        cfg,frame=settings(scene)
        key=frame['seed']
        if self.home is None or key!=self.home_seed:
            pose=frame.get('pose')
            self.home=(Matrix.Translation((pose['x'],pose['y'],0.))@Matrix.Rotation(pose['yaw'],4,'Z')) if pose else scene.objects['Jetank_Rig'].matrix_world.copy()
            self.home_seed=key

    def ensure_scratch(self):
        if self.scratch is None:
            SCRATCH.mkdir(exist_ok=True)
            self.scratch=tempfile.TemporaryDirectory(prefix='live_',dir=SCRATCH)
        return Path(self.scratch.name)

    def ensure_draw(self):
        if self.draw_handle is None:self.draw_handle=bpy.types.SpaceView3D.draw_handler_add(self.draw,(),'WINDOW','POST_PIXEL')

    def ensure_timer(self):
        if self.timer is None:
            self.timer=self.tick
            bpy.app.timers.register(self.timer,first_interval=.02)

    def start_preview(self,context):
        self.bind(context);self.preview=True;self.requested=True
        self.frames.clear();self.latencies.clear();self.errors=0
        self.scene.pjt8_compare=False
        self.ensure_scratch();self.ensure_draw();self.ensure_timer();self.area.tag_redraw()
        self.scene.pjt8_preview_status='EEVEE GPU · 준비 중 (Cycles와 조명/그림자 차이 있음)'

    def stop_preview(self):
        self.stop_autonomy('preview_stopped')
        self.preview=False;self.requested=False;self.pending_job=None
        self.stop_drive()
        if self.job and self.job['kind']=='precision':self.cancel_job()
        self.release_gpu()
        clear_projection_cache()
        if self.draw_handle is not None:
            bpy.types.SpaceView3D.draw_handler_remove(self.draw_handle,'WINDOW');self.draw_handle=None
        self.live_rgb=self.paired_fast=self.precision_rgb=None
        remove_scratch(self.scratch);self.scratch=None
        self.remove_idle_timer()
        if self.scene:self.scene.pjt8_preview_status='미리보기 중지 · GPU/입력 해제'
        if self.area:self.area.tag_redraw()

    def remove_idle_timer(self):
        if self.timer is not None and not self.preview and self.job is None and self.pending_job is None:
            if bpy.app.timers.is_registered(self.timer):bpy.app.timers.unregister(self.timer)
            self.timer=None
        if not self.preview and self.job is None and self.pending_job is None and self.driver is None:self.detach_handlers()

    def release_gpu(self):
        self.live_texture=self.paired_texture=self.precision_texture=None
        if self.offscreen is not None:
            try:self.offscreen.free()
            except (ReferenceError,RuntimeError):pass
            self.offscreen=None;self.offscreen_size=None

    def stop_drive(self):
        if self.driver is not None:
            op=self.driver;self.driver=None
            op.finish()

    def stop_autonomy(self,reason='user_stopped'):
        if self.autonomy:self.autonomy.finish(reason)

    def reset_home(self,context):
        self.stop_autonomy('reset_home')
        self.bind(context)
        if self.driver:self.driver.input.clear(block_held=True)
        self.scene.objects['Jetank_Rig'].matrix_world=self.home.copy()
        context.view_layer.update();self.requested=True;self.area.tag_redraw()
        self.remove_idle_timer()

    def queue_job(self,context,kind):
        self.stop_autonomy('manual_capture')
        self.bind(context)
        if self.job is not None or self.pending_job is not None:raise ValueError('현재 정밀 확인/촬영이 끝난 뒤 다시 실행하세요.')
        if not self.preview:self.start_preview(context)
        if self.driver:self.driver.input.clear(block_held=True)
        self.ensure_scratch();self.ensure_draw();self.ensure_timer()
        # The next timer update samples latest state, obtains matching EEVEE pixels, and serializes
        # that exact scene before returning to Blender's event loop. There is no job queue.
        self.pending_job=kind
        self.scene.pjt8_job_status='스냅샷 준비 중 · '+kind
        self.area.tag_redraw()

    def fast_frame(self,context):
        started=time.perf_counter();changed_at=self.changed_at;self.last_frame_started=started
        scene=self.scene;cfg,frame=settings(scene)
        model=render_geometry(camera_model(cfg,frame),cfg,scene.pjt8_preview_source_scale)
        size=(model['render_width'],model['render_height'])
        if self.offscreen is None or self.offscreen_size!=size:
            if self.offscreen is not None:self.offscreen.free()
            self.offscreen=gpu.types.GPUOffScreen(*size,format='RGBA8');self.offscreen_size=size
        space=context.space_data
        changes=[]
        def set_value(obj,key,value):
            if getattr(obj,key)==value:return
            changes.append((obj,key,getattr(obj,key)));setattr(obj,key,value)
        try:
            set_value(space.shading,'type','MATERIAL')
            set_value(space.shading,'use_scene_lights',True);set_value(space.shading,'use_scene_world',True)
            set_value(space.shading,'use_compositor','DISABLED')
            set_value(space.overlay,'show_overlays',False)
            for key,value in dict(view_transform=cfg.get('appearance',{}).get('view_transform','AgX'),look='None',exposure=0.,gamma=1.).items():set_value(scene.view_settings,key,value)
            self.offscreen.draw_view3d(scene,context.view_layer,space,context.region,scene.camera.matrix_world.inverted(),
                                      projection_matrix(model,scene.camera),do_color_management=True,draw_background=True)
            drawn=time.perf_counter()
            with self.offscreen.bind():
                buffer=gpu.state.active_framebuffer_get().read_color(0,0,*size,4,0,'UBYTE')
                raw=np.asarray(buffer,dtype=np.uint8).reshape(size[1],size[0],4)[::-1,:,:3].astype(np.float32)/255
            read=time.perf_counter()
        finally:
            for obj,key,value in reversed(changes):setattr(obj,key,value)
        clean,rgb=process_camera_rgb(raw,model,cfg,frame['seed'])
        processed=time.perf_counter()
        self.jpeg_status='JPEG OFF (compression omitted)'
        if scene.pjt8_preview_jpeg and cfg['image'].get('format')=='JPEG':rgb,self.jpeg_status=jpeg_preview(rgb,cfg['jpeg'],self.ensure_scratch())
        ended=time.perf_counter()
        self.render_ms=(ended-started)*1000
        self.frame_serial+=1;self.sample_changed_at=changed_at or started;self.frame_ready_at=ended
        self.changed_at=None
        self.metrics.update({'frame_ms':self.render_ms,'image_ready_latency_ms':(ended-self.sample_changed_at)*1000,
                      'source_size':list(size),'source_scale':scene.pjt8_preview_source_scale,
                      'engine':'EEVEE material GPU offscreen','jpeg':self.jpeg_status,'scene_revision':self.revision,
                      'stages_ms':{'geometry_draw':(drawn-started)*1000,'readback':(read-drawn)*1000,'isp':(processed-read)*1000,'jpeg':(ended-processed)*1000},
                      'measurement':'unique live HUD frames submitted on CPU; state-change to HUD submission includes render/ISP/JPEG/upload/UI wait; monitor scan-out excluded'})
        return rgb,model

    def presented(self):
        if self.presented_serial==self.frame_serial:return
        now=time.perf_counter();self.presented_serial=self.frame_serial
        self.frames.append(now);self.latencies.append((now-self.sample_changed_at)*1000)
        fps=(len(self.frames)-1)/(self.frames[-1]-self.frames[0]) if len(self.frames)>1 else 0.
        self.metrics.update(fps=fps,frames_in_window=len(self.frames),update_latency_ms=self.latencies[-1],
                            p95_update_latency_ms=float(np.percentile(self.latencies,95)),hud_wait_and_upload_ms=(now-self.frame_ready_at)*1000)
        self.scene.pjt8_preview_status='%.1f FPS | frame %.1f ms | update %.1f ms'%(fps,self.render_ms,self.latencies[-1])

    def start_snapshot(self,kind,fast_rgb):
        if self.driver:self.driver.input.clear(block_held=True)
        bpy.context.view_layer.update()
        state=scene_state(self.scene)
        temp=tempfile.TemporaryDirectory(prefix='job_',dir=SCRATCH)
        folder=Path(temp.name);snapshot=folder/'snapshot.blend'
        try:
            bpy.data.libraries.write(str(snapshot),{self.scene},path_remap='ABSOLUTE',compress=False)
            output=ROOT/'datasets'/datetime.datetime.now().strftime('manual_%Y%m%d_%H%M%S_%f') if kind=='capture' else None
            job={'kind':kind,'scene_name':self.scene.name,'state_hash':state_hash(state),'jpeg':bool(self.scene.pjt8_preview_jpeg),
                 'fast_source_scale':self.scene.pjt8_preview_source_scale,'fast_jpeg_status':self.jpeg_status,
                 'output':str(output) if output else None}
            (folder/'job.json').write_text(json.dumps(job),encoding='utf-8')
            command=[bpy.app.binary_path,'--background',str(snapshot),'--python-exit-code','1','--python',str(ROOT/'preview_jobs.py'),'--',str(folder/'job.json')]
            with (folder/'worker.log').open('w',encoding='utf-8') as log:
                process=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            self.job=dict(job,process=process,temp=temp,folder=folder,fast_rgb=fast_rgb.copy(),started=time.perf_counter())
            self.scene.pjt8_job_status='Cycles 처리 중 · UI/주행 계속 사용 가능'
        except Exception:
            remove_scratch(temp);raise

    def poll_job(self):
        job=self.job
        if job is None or job['process'].poll() is None:return
        folder=job['folder'];result_path=folder/'result.json'
        try:
            result=json.loads(result_path.read_text(encoding='utf-8')) if result_path.exists() else {'status':'error','error':(folder/'worker.log').read_text(encoding='utf-8',errors='replace')[-1800:]}
            if result['status']!='complete':raise RuntimeError(result.get('error','Worker failed'))
            self.precision_rgb=np.load(folder/'result.npy',allow_pickle=False).copy()
            self.paired_fast=job['fast_rgb'];self.paired_texture=None;self.precision_texture=None
            difference=np.abs(self.paired_fast.astype(float)-self.precision_rgb.astype(float))
            result['fast_vs_precision']={'mean_absolute_rgb_dn':float(difference.mean()),'p95_absolute_rgb_dn':float(np.percentile(difference,95)),
                                         'same_snapshot':True,'fast_source_scale':job['fast_source_scale'],'fast_jpeg_status':job['fast_jpeg_status'],
                                         'note':'EEVEE and Cycles lighting/shadows differ; numerical equality is not expected'}
            result['wall_seconds']=time.perf_counter()-job['started'];self.last_result=result
            self.scene.pjt8_job_status='%s 완료 · %.1f s · EEVEE/Cycles MAE %.1f DN'%(job['kind'],result['wall_seconds'],difference.mean())
            if job['kind']=='capture':self.scene.pjt8_status=result['output']
            if self.draw_handle is not None and job['kind']=='precision':self.scene.pjt8_compare=True
        except Exception as exc:
            self.scene.pjt8_job_status='처리 실패: '+str(exc)[:500];self.last_result={'status':'error','error':str(exc)}
        finally:
            self.job=None;remove_scratch(job['temp'])
            if self.area:self.area.tag_redraw()

    def cancel_job(self):
        job=self.job
        if job is None:return
        p=job['process']
        if p.poll() is None:
            p.terminate()
            try:p.wait(timeout=1)
            except subprocess.TimeoutExpired:p.kill();p.wait(timeout=1)
        if job['kind']=='capture' and job['output']:
            manifest=Path(job['output'])/'manifest.json'
            if manifest.exists():
                data=json.loads(manifest.read_text(encoding='utf-8'))
                if data.get('status')!='complete':data['status']='interrupted';manifest.write_text(json.dumps(data,indent=2),encoding='utf-8')
        self.job=None;remove_scratch(job['temp'])

    def tick(self):
        try:
            if self.errors>=3:
                message=self.scene.pjt8_preview_status;self.stop_preview();self.scene.pjt8_preview_status=message;return None
            if not any(w==self.window for w in bpy.context.window_manager.windows) or not any(a==self.area for a in self.window.screen.areas):
                self.shutdown();return None
            self.poll_job()
            if self.autonomy:self.autonomy.poll()
            frozen=self.preview and self.scene.pjt8_compare and self.precision_rgb is not None
            if frozen:self.scene.pjt8_preview_status='비교 고정 화면 · 실시간 갱신 일시정지'
            if self.preview and not frozen:
                now=time.perf_counter()
                if now-self.last_request>=1/max(1,self.scene.pjt8_preview_fps):
                    self.requested=True;self.last_request=now;self.area.tag_redraw()
            # Never start a second EEVEE viewport render from POST_PIXEL: Blender
            # 5.3's draw manager is not safely re-entrant on the installed drivers.
            # Render between UI events, then let the draw handler upload the HUD.
            if self.pending_job or (self.preview and not frozen and self.requested and (not self.autonomy or self.autonomy.wants_frame) and time.perf_counter()-self.last_frame_started>=1/max(1,self.scene.pjt8_preview_fps)):
                region=next(r for r in self.area.regions if r.type=='WINDOW')
                self.in_draw=True
                try:
                    with bpy.context.temp_override(window=self.window,area=self.area,region=region):
                        self.requested=False
                        rgb,model=self.fast_frame(bpy.context)
                        self.live_rgb=rgb;self.live_texture=None
                        if self.autonomy:self.autonomy.capture(rgb)
                        if self.pending_job:
                            kind=self.pending_job;self.pending_job=None
                            self.start_snapshot(kind,rgb)
                    self.area.tag_redraw()
                finally:self.in_draw=False
            if not self.preview and self.job is None and self.pending_job is None:
                self.timer=None
                if self.driver is None:self.detach_handlers()
                return None
            return .02
        except Exception as exc:
            message='미리보기 중지: '+str(exc)
            self.shutdown()
            if self.scene:self.scene.pjt8_preview_status=message
            print('PJT8_PREVIEW_STOP',repr(exc),flush=True)
            return None

    def draw(self):
        if self.in_draw or bpy.context.area!=self.area or bpy.context.region.type!='WINDOW':return
        self.in_draw=True
        try:
            if self.live_rgb is None:return
            compare=self.scene.pjt8_compare and self.precision_rgb is not None
            region=bpy.context.region
            size=min(self.scene.pjt8_preview_size,max(112,region.height-170),max(112,(region.width-50)/(2 if compare else 1)))
            x,y=18,28
            gpu.state.blend_set('ALPHA')
            draw_rect(x-8,y-22,size*(2 if compare else 1)+(20 if compare else 0)+16,size+104,(.025,.035,.05,.94))
            if compare:
                if self.paired_texture is None:self.paired_texture=texture_from_rgb(self.paired_fast)
                if self.precision_texture is None:self.precision_texture=texture_from_rgb(self.precision_rgb)
                draw_texture(self.paired_texture,x,y,size);draw_texture(self.precision_texture,x+size+20,y,size)
                text_at('EEVEE · frozen snapshot',x,y+size+10)
                text_at('Cycles · same snapshot',x+size+20,y+size+10)
                text_at('Comparison is frozen; uncheck comparison to return to live.',x,y+size+34,12)
            else:
                if self.live_texture is None:self.live_texture=texture_from_rgb(self.live_rgb)
                draw_texture(self.live_texture,x,y,size)
                self.presented()
                text_at('JETANK 224 x 224 · EEVEE LIVE (not Cycles)',x,y+size+10)
                text_at(self.scene.pjt8_preview_status,x,y+size+34,12)
            text_at(self.jpeg_status+' | fisheye + blur + sharpen + tone/WB + vignette + noise',x,y-16,10)
            if self.driver:text_at('DRIVE  W/A/S/D  Shift slow  Space stop  C capture  Esc exit',x,y+size+57,11,(1,.8,.3,1))
            if self.autonomy:text_at('MODEL  '+self.scene.pjt8_auto_status+' | Space / Esc stop',x,y+size+57,11,(.3,1.,.8,1))
        except Exception as exc:
            self.errors+=1;self.scene.pjt8_preview_status='미리보기 오류: '+str(exc)
            print('PJT8_PREVIEW_ERROR',repr(exc),flush=True)
            if self.errors>=3:self.preview=False;self.requested=False;self.pending_job=None
        finally:
            gpu.state.blend_set('NONE');self.in_draw=False

    def shutdown(self):
        self.stop_preview();self.cancel_job()
        if self.timer is not None and bpy.app.timers.is_registered(self.timer):bpy.app.timers.unregister(self.timer)
        self.timer=None
        self.detach_handlers()


def session():
    current=bpy.app.driver_namespace.get(NAMESPACE)
    if current is None:
        current=PreviewSession();bpy.app.driver_namespace[NAMESPACE]=current
    return current


def reset_session():
    current=bpy.app.driver_namespace.pop(NAMESPACE,None)
    if current:current.shutdown()


class PJT8_OT_preview_toggle(bpy.types.Operator):
    bl_idname='pjt8.preview_toggle';bl_label='카메라 미리보기 시작/중지'
    def execute(self,context):
        manager=session()
        try:
            if manager.preview:manager.stop_preview()
            else:manager.start_preview(context)
            return {'FINISHED'}
        except Exception as exc:self.report({'ERROR'},str(exc));return {'CANCELLED'}


class PJT8_OT_precision(bpy.types.Operator):
    bl_idname='pjt8.precision';bl_label='정밀 화면 확인 (저장 안 함)'
    def execute(self,context):
        try:session().queue_job(context,'precision');return {'FINISHED'}
        except Exception as exc:self.report({'ERROR'},str(exc));return {'CANCELLED'}


class PJT8_OT_home(bpy.types.Operator):
    bl_idname='pjt8.home';bl_label='시작 위치 복귀'
    def execute(self,context):
        try:session().reset_home(context);return {'FINISHED'}
        except Exception as exc:self.report({'ERROR'},str(exc));return {'CANCELLED'}


class PJT8_OT_keyboard_drive(bpy.types.Operator):
    bl_idname='pjt8.keyboard_drive';bl_label='주행 조작 시작/종료'
    bl_description='가상 Jetank 키보드 조작. W/A/S/D, 방향키, Shift 저속, Space 정지, Esc 종료. 속도/응답은 실측 전 근사입니다.'
    def execute(self,context):return self.invoke(context,None)

    def invoke(self,context,event):
        manager=session()
        manager.stop_autonomy('keyboard_control')
        if manager.driver is not None:manager.stop_drive();return {'FINISHED'}
        try:manager.bind(context)
        except Exception as exc:self.report({'ERROR'},str(exc));return {'CANCELLED'}
        cfg,_=settings(context.scene)
        self.input=KeyboardDrive(cfg.get('interactive',{}).get('drive_max_dt_s',.05))
        self.manager=manager;self.wm=context.window_manager;self.window=context.window;self.exiting=False
        self.event_timer=self.wm.event_timer_add(.02,window=self.window)
        manager.driver=self
        context.window_manager.modal_handler_add(self)
        context.scene.pjt8_drive_status='조작 중 · 마우스를 3D 화면에 놓으세요 · C 촬영 / Esc 종료'
        return {'RUNNING_MODAL'}

    def finish(self):
        self.exiting=True;self.input.clear()
        if self.event_timer is not None:self.wm.event_timer_remove(self.event_timer);self.event_timer=None
        if self.manager.driver==self:self.manager.driver=None
        if self.manager.scene:self.manager.scene.pjt8_drive_status='조작 종료'
        self.manager.remove_idle_timer()

    def cancel(self,context):self.finish()

    def modal(self,context,event):
        if self.exiting:return {'CANCELLED','PASS_THROUGH'}
        manager=self.manager;scene=manager.scene
        if event.type=='WINDOW_DEACTIVATE' or not foreground_this_process():
            self.input.clear();scene.pjt8_drive_status='포커스 해제 · 정지 (다시 키를 눌러 이동)'
            return {'PASS_THROUGH'}
        if event.type=='ESC' and event.value=='PRESS':self.finish();return {'CANCELLED'}
        if event.type=='SPACE' and event.value=='PRESS':self.input.clear(block_held=True);return {'RUNNING_MODAL'}
        # Blender 5.3 Event has no ``timer`` property. Extra timer events are safe:
        # elapsed time, not the number of events, determines the integration.
        if event.type=='TIMER':
            if manager.pending_job:self.input.clear(block_held=True);return {'RUNNING_MODAL'}
            cfg,_=settings(scene);pose,objects=actual_pose_and_obstacles(scene)
            candidate=self.input.step(pose,time.perf_counter(),scene.pjt8_drive_speed,math.radians(scene.pjt8_drive_turn),cfg['drive'])
            if scene.pjt8_drive_collision and collides(candidate,objects,cfg['robot'],cfg['robot']['clearance_margin_m']):
                self.input.velocities=(0.,0.);candidate=pose
            rig=scene.objects.get('Jetank_Rig')
            if rig is None:self.finish();return {'CANCELLED'}
            if candidate!=pose:
                rig.location.x=candidate['x'];rig.location.y=candidate['y'];rig.rotation_euler.z=candidate['yaw']
                context.view_layer.update();manager.requested=True;manager.area.tag_redraw()
            return {'RUNNING_MODAL'}
        # Releases are processed even when the cursor has moved onto the sidebar.
        if event.value=='RELEASE' and self.input.event(event.type,'RELEASE'):return {'RUNNING_MODAL'}
        inside=inside_viewport(manager.area,event.mouse_x,event.mouse_y)
        if not inside:
            if event.type in ('LEFTMOUSE','RIGHTMOUSE'):self.input.clear(block_held=True)
            return {'PASS_THROUGH'}
        if event.type in KEY_ACTIONS and event.value=='PRESS' and getattr(event,'is_repeat',False) and event.type not in self.input.keys:
            return {'RUNNING_MODAL'}
        if self.input.event(event.type,event.value):return {'RUNNING_MODAL'}
        if event.type=='C' and event.value=='PRESS':
            try:manager.queue_job(context,'capture')
            except Exception as exc:self.report({'WARNING'},str(exc))
            return {'RUNNING_MODAL'}
        return {'PASS_THROUGH'}


CLASSES=(PJT8_OT_preview_toggle,PJT8_OT_precision,PJT8_OT_home,PJT8_OT_keyboard_drive)
