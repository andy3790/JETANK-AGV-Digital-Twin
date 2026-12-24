# SPDX-License-Identifier: GPL-3.0-or-later
"""Interactive learned driving on the existing Blender camera/preview session."""
import copy
from datetime import datetime
import json
from pathlib import Path

import bpy
import numpy as np

from model_bridge import ModelBridge
from preview_jobs import scene_state, state_hash
from renderer import actual_pose_and_obstacles, write_png
from sim_core import Episode, Recorder, choose_sim, validate_config
from jetank_ml.common import pixel_waypoints

ROOT = Path(__file__).resolve().parent
LABELS = {"road_not_visible_search_required": "도로 관측 불가", "no_observable_forward_waypoint": "전방 목표점 없음",
          "no_observable_clear_candidate": "통과 가능 경로 없음", "tracking": "도로 추종", "recovery": "도로 복귀",
          "stalled": "정체", "collision": "충돌", "lap_complete": "완주", "time_limit": "시간 종료",
          "user_stopped": "사용자 중지", "preview_stopped": "미리보기 중지", "manual_move": "수동 이동",
          "keyboard_control": "키보드 조작", "reset_home": "시작 위치 복귀"}


class AutonomousRun:
    def __init__(self, manager, context):
        self.manager = manager
        self.scene = context.scene
        self.bridge = None
        self.recorder = None
        self.episode = None
        self.ready = False
        self.closed = False
        self.pending_image = None
        self.saved_camera_options = (self.scene.pjt8_preview_jpeg, self.scene.pjt8_preview_source_scale)
        self.options = dict(seconds=self.scene.pjt8_auto_seconds, dt=self.scene.pjt8_auto_dt,
                            speed=self.scene.pjt8_auto_speed, stall_seconds=self.scene.pjt8_auto_stall,
                            renderer="EEVEE_material_viewport", jpeg=True, source_scale=1., blender_version=bpy.app.version_string)
        if manager.job or manager.pending_job:
            raise ValueError("촬영/정밀 확인 작업이 끝난 뒤 시작하세요.")
        model = bpy.path.abspath(self.scene.pjt8_model_file)
        if not model or not Path(model).is_file():
            raise ValueError("학습한 ONNX 파일과 같은 이름의 JSON을 선택하세요.")
        python = bpy.path.abspath(self.scene.pjt8_inference_python) if self.scene.pjt8_inference_python else None
        manager.stop_drive()
        manager.start_preview(context)
        self.scene.pjt8_preview_jpeg = True
        self.scene.pjt8_preview_source_scale = 1.
        try:
            self.bridge = ModelBridge(model, python)
        except Exception:
            self.scene.pjt8_preview_jpeg, self.scene.pjt8_preview_source_scale = self.saved_camera_options
            raise
        self.scene.pjt8_auto_status = "모델을 불러오는 중"
        self.scene.pjt8_auto_result = ""

    @property
    def wants_frame(self):
        return self.ready and not self.closed and self.bridge.pending is None

    def poll(self):
        try:
            message = self.bridge.poll()
            if message is None:
                return
            if message["type"] == "ready":
                self.spec = message["contract"]
                config = copy.deepcopy(json.loads(self.scene["pjt8_config_json"]))
                frame = copy.deepcopy(json.loads(self.scene["pjt8_frame_json"]))
                validate_config(config, self.spec, frame["layout"]["route_id"])
                pose, obstacles = actual_pose_and_obstacles(self.scene)
                frame["pose"] = pose
                self.episode = Episode(frame, config, obstacles, self.options["seconds"], self.options["dt"], self.options["stall_seconds"], bidirectional=pixel_waypoints(self.spec), motion_spec=self.spec)
                directory = ROOT / "evaluations" / datetime.now().strftime("interactive_%Y%m%d_%H%M%S_%f")
                self.recorder = Recorder(directory, self.episode, message["metadata"], self.options)
                self.scene.pjt8_auto_result = str(directory)
                self.ready = True
                self.expected_state = state_hash(scene_state(self.scene))
                self.manager.requested = True
                self.scene.pjt8_auto_status = "자동 주행 · 데모 모델" if message["metadata"].get("smoke_limited") else "자동 주행 중"
                if self.episode.termination:
                    self.finish()
                return
            if state_hash(scene_state(self.scene)) != self.pending_state:
                raise RuntimeError("추론 중 장면이 변경되어 평가를 중지했습니다.")
            outputs = [np.asarray(value) for value in message["outputs"]]
            command = choose_sim(outputs, self.spec, self.episode.config["drive"], self.options["speed"], message.get("motions"), self.episode.motion_supervisor)
            row = self.episode.advance(command, message["inference_ms"])
            self.recorder.append(row, outputs, self.pending_image)
            rig = self.scene.objects["Jetank_Rig"]
            rig.location.x, rig.location.y = self.episode.pose["x"], self.episode.pose["y"]
            rig.rotation_euler.z = self.episode.pose["yaw"]
            bpy.context.view_layer.update()
            self.expected_state = state_hash(scene_state(self.scene))
            self.pending_image = None
            self.manager.requested = True
            self.scene.pjt8_auto_status = "%.1fs | %s | %.0f%%" % (self.episode.time, LABELS.get(command["reason"], command["reason"]), max(0., self.episode.progress / self.episode.route_length * 100))
            if self.episode.termination:
                self.finish()
        except Exception as exc:
            self.finish("error", str(exc))

    def capture(self, rgb):
        if not self.wants_frame:
            return
        try:
            self.pending_state = state_hash(scene_state(self.scene))
            if self.pending_state != self.expected_state:
                raise RuntimeError("장면이 변경되어 평가를 중지했습니다.")
            if not self.scene.pjt8_preview_jpeg or abs(self.scene.pjt8_preview_source_scale - 1.) > 1e-6:
                raise RuntimeError("자동 주행 중 카메라 설정이 변경되었습니다.")
            self.pending_image = "frames/%06d.png" % self.episode.steps
            write_png(self.recorder.directory / self.pending_image, rgb)
            self.bridge.submit(rgb, self.episode.inference_state(self.spec))
        except Exception as exc:
            self.finish("error", str(exc))

    def finish(self, reason="user_stopped", error=None, update_ui=True):
        if self.closed:
            return
        self.closed = True
        try:
            if self.recorder:
                self.recorder.finish(reason, error)
        finally:
            if self.bridge:
                self.bridge.close()
            if self.manager.autonomy is self:
                self.manager.autonomy = None
            if update_ui:
                self.scene.pjt8_preview_jpeg, self.scene.pjt8_preview_source_scale = self.saved_camera_options
                code = self.episode.termination if self.episode else reason
                self.scene.pjt8_auto_status = ("오류: " + error) if error else "종료: " + LABELS.get(code, code)
                self.manager.requested = True


class PJT8_OT_autonomous(bpy.types.Operator):
    bl_idname = "pjt8.autonomous"
    bl_label = "모델 자동 주행 시작/중지"
    bl_description = "카메라 영상으로 모델을 실행하고 가상 트랙 주행 결과를 기록합니다. Space/Esc로 중지합니다."

    def execute(self, context):
        return self.invoke(context, None)

    def invoke(self, context, event):
        import interactive_preview as live
        manager = live.session()
        if manager.autonomy:
            manager.autonomy.finish()
            return {"FINISHED"}
        try:
            self.run = AutonomousRun(manager, context)
            manager.autonomy = self.run
            context.window_manager.modal_handler_add(self)
            return {"RUNNING_MODAL"}
        except Exception as exc:
            context.scene.pjt8_auto_status = "오류: " + str(exc)
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}

    def modal(self, context, event):
        if self.run.closed:
            return {"FINISHED"}
        if event.type in ("ESC", "SPACE") and event.value == "PRESS":
            self.run.finish()
            return {"CANCELLED"}
        return {"PASS_THROUGH"}

    def cancel(self, context):
        self.run.finish()


class PJT8_OT_evaluation_report(bpy.types.Operator):
    bl_idname = "pjt8.evaluation_report"
    bl_label = "평가 보고서 열기"

    def execute(self, context):
        path = Path(context.scene.pjt8_auto_result) / "index.html"
        if not path.is_file():
            self.report({"ERROR"}, "주행이 끝나면 보고서가 생성됩니다.")
            return {"CANCELLED"}
        bpy.ops.wm.url_open(url=path.resolve().as_uri())
        return {"FINISHED"}


CLASSES = (PJT8_OT_autonomous, PJT8_OT_evaluation_report)
