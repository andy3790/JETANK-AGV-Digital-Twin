# SPDX-License-Identifier: GPL-3.0-or-later
"""Session-local Blender sidebar. No add-on installation or auto-run preference changes."""
import datetime
import json
import math
import subprocess
import sys
from pathlib import Path

import bpy
from bpy.props import EnumProperty, IntProperty, StringProperty, FloatProperty, BoolProperty

ROOT = Path(__file__).resolve().parent
if not (ROOT/"geometry.py").is_file():
    # Text Editor execution uses <scene.blend>/<text name> as __file__.
    ROOT = Path(bpy.data.filepath).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))
from geometry import load_config, sample_layout, collides
from renderer import setup_viewport, actual_pose_and_obstacles
from drive_model import integrate
import interactive_preview as live
import autonomous
from model_bridge import default_model, find_python
from collect import prepare_sample

SCENARIO_NAMES = [("on_track","정상 주행",""),("left_departure","왼쪽 이탈",""),
                  ("right_departure","오른쪽 이탈",""),("heading_error","방향 틀어짐",""),
                  ("reverse","역방향",""),("lost","길 없음",""),
                  ("obstacle","전방 장애물",""),("black_distractor","검은 방해 물체","")]


class PJT8_OT_sample(bpy.types.Operator):
    bl_idname = "pjt8.sample"
    bl_label = "새 장면 만들기"
    bl_description = "현재 장면을 선택한 상황으로 교체합니다. 생성 설정은 config.json에서 읽습니다."
    def execute(self,context):
        scene = context.scene
        manager=live.session();was_running=manager.preview
        manager.stop_preview()
        config = load_config(ROOT/"config.json")
        prepare_sample(config,sample_layout(config,scene.pjt8_seed),scene.pjt8_scenario,scene.pjt8_seed+1)
        scene.pjt8_seed += 1
        manager.bind(context)
        if was_running:manager.start_preview(context)
        else:manager.remove_idle_timer()
        self.report({"INFO"},"새 장면을 생성했습니다. Jetank_Rig를 이동해 시점을 바꿀 수 있습니다.")
        return {"FINISHED"}


class PJT8_OT_move(bpy.types.Operator):
    bl_idname = "pjt8.move"
    bl_label = "로봇 이동"
    direction: EnumProperty(items=[("FORWARD","Forward",""),("BACK","Back",""),("LEFT","Left",""),("RIGHT","Right","")])
    def execute(self,context):
        rig = context.scene.objects.get("Jetank_Rig")
        live.session().stop_autonomy('manual_move')
        if rig is None:
            return {"CANCELLED"}
        if self.direction in ("LEFT","RIGHT"):
            rig.rotation_euler.z += math.radians(10 if self.direction=="LEFT" else -10)
        else:
            distance = 0.10 if self.direction=="FORWARD" else -0.10
            rig.location.x += distance*math.cos(rig.rotation_euler.z)
            rig.location.y += distance*math.sin(rig.rotation_euler.z)
        context.view_layer.update()
        return {"FINISHED"}


class PJT8_OT_camera(bpy.types.Operator):
    bl_idname = "pjt8.camera"
    bl_label = "카메라 / 전체 보기"
    def execute(self,context):
        space = context.space_data
        if space.type == "VIEW_3D":
            if space.region_3d.view_perspective == "CAMERA":
                space.region_3d.view_perspective = "PERSP"
                setup_viewport(json.loads(context.scene.get('pjt8_config_json','{}')))
            else:
                space.region_3d.view_perspective = "CAMERA"
                space.shading.type = "MATERIAL"
                space.shading.use_scene_lights = True
                space.shading.use_scene_world = True
        return {"FINISHED"}


class PJT8_OT_drive(bpy.types.Operator):
    bl_idname = 'pjt8.drive'
    bl_label = '좌우 모터값으로 이동 미리보기'
    bl_description = '가정한 속도·응답 지연으로만 계산합니다. 실측 성능이나 실제 장비 제어가 아닙니다.'
    def execute(self,context):
        live.session().stop_autonomy('manual_motor_control')
        scene=context.scene
        cfg=json.loads(scene['pjt8_config_json'])
        if 'drive' not in cfg:
            self.report({'ERROR'},'새 장면 만들기를 먼저 실행하세요.');return {'CANCELLED'}
        pose,objects=actual_pose_and_obstacles(scene)
        velocities=(0.0,0.0)
        count=max(1,math.ceil(scene.pjt8_drive_seconds/.01))
        for _ in range(count):
            candidate,velocities=integrate(pose,velocities,scene.pjt8_left_motor,scene.pjt8_right_motor,scene.pjt8_drive_seconds/count,cfg['drive'])
            if collides(candidate,objects,cfg['robot'],cfg['robot']['clearance_margin_m']):
                break
            pose=candidate
        rig=scene.objects['Jetank_Rig']
        rig.location.x=pose['x'];rig.location.y=pose['y'];rig.rotation_euler.z=pose['yaw']
        context.view_layer.update()
        self.report({'INFO'},'주행 근사 미리보기 완료. 실제 속도/미끄러짐은 미측정입니다.')
        return {'FINISHED'}


class PJT8_OT_capture(bpy.types.Operator):
    bl_idname = "pjt8.capture"
    bl_label = "현재 시점 이미지 + 라벨 저장"
    bl_description = "장면 스냅샷을 고정한 뒤 별도 프로세스에서 RGB·마스크·통행 라벨을 저장합니다. 주행 중 C 키도 사용할 수 있습니다."
    def execute(self,context):
        try:
            live.session().queue_job(context,'capture')
            self.report({"INFO"},"현재 장면 촬영을 예약했습니다. 처리 상태는 PJT8 패널에서 확인하세요.")
        except Exception as exc:
            self.report({"ERROR"},str(exc))
            return {"CANCELLED"}
        return {"FINISHED"}


class PJT8_OT_batch(bpy.types.Operator):
    bl_idname = "pjt8.batch"
    bl_label = "자동 수집 시작 (별도 프로세스)"
    bl_description = "config.json 기준으로 8가지 상황을 수집합니다. 현재 장면의 수동 편집은 일괄 생성에 반영되지 않습니다."
    def execute(self,context):
        scene = context.scene
        output = ROOT/"datasets"/datetime.datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
        log_path = output.with_suffix(".log")
        log_path.parent.mkdir(parents=True,exist_ok=True)
        command = [bpy.app.binary_path,"--background","--factory-startup","--python-exit-code","1","--python",str(ROOT/"collect.py"),"--","collect","--count",str(scene.pjt8_count),"--seed",str(scene.pjt8_seed),"--output",str(output)]
        with log_path.open("w",encoding="utf-8") as log:
            process = subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        scene.pjt8_status = "PID %s | %s"%(process.pid,output)
        self.report({"INFO"},"수집 시작. 로그: "+str(log_path))
        return {"FINISHED"}


class PJT8_PT_panel(bpy.types.Panel):
    bl_label = "PJT8 가상 트랙"
    bl_idname = "PJT8_PT_panel"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "PJT8"
    def draw(self,context):
        layout,scene = self.layout,context.scene
        manager=live.session()
        layout.label(text="사진 기반 근사 환경 · 실측 전")
        box=layout.box();box.label(text='학습 모델 · 자동 주행 평가')
        fields=box.column();fields.enabled=manager.autonomy is None
        fields.prop(scene,'pjt8_model_file',text='모델 파일')
        fields.prop(scene,'pjt8_inference_python',text='Python')
        row=fields.row(align=True);row.prop(scene,'pjt8_auto_seconds',text='시간(s)');row.prop(scene,'pjt8_auto_dt',text='간격(s)')
        row=fields.row(align=True);row.prop(scene,'pjt8_auto_speed',text='속도(m/s)');row.prop(scene,'pjt8_auto_stall',text='정체(s)')
        box.operator('pjt8.autonomous',text='자동 주행 중지' if manager.autonomy else '모델 자동 주행 시작',icon='PAUSE' if manager.autonomy else 'PLAY')
        box.label(text=scene.pjt8_auto_status)
        box.label(text='Space / Esc 중지 · 고정 간격 가상 시간')
        box.prop(scene,'pjt8_auto_result',text='평가 결과')
        row=box.row();row.enabled=manager.autonomy is None and bool(scene.pjt8_auto_result)
        row.operator('pjt8.evaluation_report',icon='FILE_FOLDER')
        box=layout.box();box.label(text='Jetank 카메라 · 224×224 + 어안/ISP')
        box.operator('pjt8.preview_toggle',text='카메라 미리보기 중지' if manager.preview else '카메라 미리보기 시작',icon='PAUSE' if manager.preview else 'PLAY')
        row=box.row();row.enabled=manager.autonomy is None
        row.prop(scene,'pjt8_preview_jpeg',text='JPEG 압축까지 보기 (임시 codec)')
        row=box.row(align=True);row.prop(scene,'pjt8_preview_fps',text='FPS 상한');row.prop(scene,'pjt8_preview_size',text='확대 크기')
        fields=box.column();fields.enabled=manager.autonomy is None
        fields.prop(scene,'pjt8_preview_source_scale',text='원본 렌더 밀도')
        fields.prop(scene,'pjt8_compare',text='같은 시점 EEVEE / Cycles 비교 (고정 화면)')
        box.label(text=scene.pjt8_preview_status)
        box.label(text='EEVEE 조명/그림자는 저장용 Cycles와 다릅니다.')
        box=layout.box();box.label(text='키보드 주행 · 실제 장비 성능 미측정')
        box.operator('pjt8.keyboard_drive',text='주행 조작 종료' if manager.driver else '주행 조작 시작',icon='PAUSE' if manager.driver else 'PLAY')
        row=box.row(align=True);row.prop(scene,'pjt8_drive_speed',text='이동 m/s');row.prop(scene,'pjt8_drive_turn',text='회전 °/s')
        box.prop(scene,'pjt8_drive_collision',text='장애물 충돌에서 정지')
        box.operator('pjt8.home',icon='LOOP_BACK')
        box.label(text='WASD / 방향키 · 조합 가능 · Shift 저속')
        box.label(text='Space 즉시 정지 · C 촬영 · Esc 종료')
        box.label(text=scene.pjt8_drive_status)
        box=layout.box()
        row=box.row();row.enabled=manager.job is None and manager.pending_job is None
        row.operator('pjt8.precision',icon='RENDER_STILL')
        row=box.row();row.enabled=manager.job is None and manager.pending_job is None
        row.operator('pjt8.capture',icon='FILE_TICK')
        box.label(text=scene.pjt8_job_status)
        box.prop(scene,'pjt8_status',text='저장 위치')
        layout.separator()
        layout.prop(scene,"pjt8_scenario",text="상황")
        layout.prop(scene,"pjt8_seed",text="시드")
        layout.operator("pjt8.sample",icon="FILE_REFRESH")
        layout.separator()
        row = layout.row(align=True)
        row.operator("pjt8.move",text="좌 10°").direction="LEFT"
        row.operator("pjt8.move",text="우 10°").direction="RIGHT"
        row = layout.row(align=True)
        row.operator("pjt8.move",text="전진 10cm").direction="FORWARD"
        row.operator("pjt8.move",text="후진 10cm").direction="BACK"
        layout.operator("pjt8.camera",icon="CAMERA_DATA")
        layout.label(text="기본 카메라 뷰는 핀홀 · HUD 영상은 어안/ISP")
        layout.label(text="이동은 위치 변경이며 물리 시뮬레이션이 아닙니다.")
        box=layout.box()
        box.label(text='차동 구동 근사 · 속도/지연 미실측')
        box.prop(scene,'pjt8_left_motor',text='왼쪽 모터')
        box.prop(scene,'pjt8_right_motor',text='오른쪽 모터')
        box.prop(scene,'pjt8_drive_seconds',text='이동 시간(s)')
        box.operator('pjt8.drive')
        layout.separator()
        layout.prop(scene,"pjt8_count",text="수집 장수")
        layout.operator("pjt8.batch",icon="RENDER_ANIMATION")
        layout.label(text="일괄 생성은 config.json을 사용합니다.")
        layout.label(text='자동 수집은 화면의 수동 편집과 독립입니다.')


CLASSES = (*live.CLASSES,*autonomous.CLASSES,PJT8_OT_sample,PJT8_OT_move,PJT8_OT_camera,PJT8_OT_drive,PJT8_OT_capture,PJT8_OT_batch,PJT8_PT_panel)


def register():
    live.reset_session()
    for cls in CLASSES:
        existing = getattr(bpy.types,cls.__name__,None)
        if existing:
            bpy.utils.unregister_class(existing)
        bpy.utils.register_class(cls)
    bpy.types.Scene.pjt8_seed = IntProperty(name="Seed",default=42,min=0,max=2000000000)
    bpy.types.Scene.pjt8_scenario = EnumProperty(items=SCENARIO_NAMES,default="on_track")
    bpy.types.Scene.pjt8_count = IntProperty(name="Count",default=80,min=1,max=100000)
    bpy.types.Scene.pjt8_status = StringProperty(name="Status",default="")
    bpy.types.Scene.pjt8_model_file=StringProperty(name='Model',subtype='FILE_PATH',default=default_model())
    try:inference_python=find_python()
    except (RuntimeError,FileNotFoundError):inference_python=''
    bpy.types.Scene.pjt8_inference_python=StringProperty(name='Inference Python',subtype='FILE_PATH',default=inference_python)
    bpy.types.Scene.pjt8_auto_seconds=FloatProperty(default=60.,min=.1,max=3600.)
    bpy.types.Scene.pjt8_auto_dt=FloatProperty(default=.1,min=.01,max=.25)
    bpy.types.Scene.pjt8_auto_speed=FloatProperty(default=.12,min=.01,max=.25)
    bpy.types.Scene.pjt8_auto_stall=FloatProperty(default=8.,min=.1,max=3600.)
    bpy.types.Scene.pjt8_auto_status=StringProperty(default='모델 선택 후 시작 · 기본 모델은 데모용')
    bpy.types.Scene.pjt8_auto_result=StringProperty(default='',subtype='DIR_PATH')
    bpy.types.Scene.pjt8_left_motor = FloatProperty(default=.4,min=-1,max=1)
    bpy.types.Scene.pjt8_right_motor = FloatProperty(default=.4,min=-1,max=1)
    bpy.types.Scene.pjt8_drive_seconds = FloatProperty(default=.5,min=.05,max=3)
    options=load_config(ROOT/'config.json').get('interactive',{})
    bpy.types.Scene.pjt8_preview_jpeg=BoolProperty(default=options.get('jpeg_preview',True))
    bpy.types.Scene.pjt8_preview_fps=FloatProperty(default=options.get('preview_fps_limit',10.),min=1,max=30)
    bpy.types.Scene.pjt8_preview_size=IntProperty(default=336,min=112,max=672)
    bpy.types.Scene.pjt8_preview_source_scale=FloatProperty(default=options.get('preview_source_scale',1.),min=.25,max=2.)
    bpy.types.Scene.pjt8_compare=BoolProperty(default=False)
    bpy.types.Scene.pjt8_preview_status=StringProperty(default='미리보기 중지 · FPS 미측정')
    bpy.types.Scene.pjt8_job_status=StringProperty(default='정밀 확인/촬영 대기')
    bpy.types.Scene.pjt8_drive_status=StringProperty(default='조작 종료')
    bpy.types.Scene.pjt8_drive_speed=FloatProperty(default=options.get('drive_speed_m_s',.12),min=.01,max=.25)
    bpy.types.Scene.pjt8_drive_turn=FloatProperty(default=options.get('drive_turn_deg_s',90.),min=5,max=180)
    bpy.types.Scene.pjt8_drive_collision=BoolProperty(default=True)
    setup_viewport(json.loads(bpy.context.scene.get('pjt8_config_json','{}')))


register()
