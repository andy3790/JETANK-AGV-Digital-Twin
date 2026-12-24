# Blender 연동 코드의 라이선스 · Blender integration license

[한국어 README](../README.md) · [English README](../README.en.md) · [GNU GPL v3 전문 / Full text](../LICENSES/GPL-3.0-or-later.txt)

**이 문서에 열거한 Blender 연동 파일은 GNU 일반 공중 사용 허가서 제3판 또는 그 이후 판(`GPL-3.0-or-later`)으로 제공합니다.** 각 파일 첫 줄에 같은 SPDX 식별자를 표시했습니다. 사용자는 자유 소프트웨어 재단이 공표한 제3판 또는 그 이후 판 중에서 선택할 수 있습니다. 관련 법이 허용하는 한 보증은 제공하지 않습니다.

**The Blender integration files listed here are free software under the GNU General Public License, version 3 or, at your option, any later version published by the Free Software Foundation (`GPL-3.0-or-later`).** Each file carries that SPDX identifier. This software comes without warranty to the extent permitted by law.

## 1. Blender API를 직접 사용하는 파일 · Direct API use

Blender 안에서 `bpy`를 불러오는 스크립트와 시험 23개입니다. 함수가 실행될 때 불러오는 경우도 포함합니다.

These 23 scripts and tests import `bpy` directly, including imports inside functions.

| 역할 · Role | 저장소 경로 · Paths |
|---|---|
| Blender 패널과 미리보기 · UI and previews | [`virtual_track/autonomous.py`](../virtual_track/autonomous.py)<br>[`virtual_track/interactive_preview.py`](../virtual_track/interactive_preview.py)<br>[`virtual_track/panel.py`](../virtual_track/panel.py)<br>[`virtual_track/preview_jobs.py`](../virtual_track/preview_jobs.py) |
| 장면과 렌더링 · Scenes and rendering | [`virtual_track/cycles_runtime.py`](../virtual_track/cycles_runtime.py)<br>[`virtual_track/drive_obstacles.py`](../virtual_track/drive_obstacles.py)<br>[`virtual_track/photo_scene.py`](../virtual_track/photo_scene.py)<br>[`virtual_track/renderer.py`](../virtual_track/renderer.py)<br>[`virtual_track/round4_camera.py`](../virtual_track/round4_camera.py) |
| 데이터 수집과 평가 · Capture and evaluation | [`virtual_track/collect.py`](../virtual_track/collect.py)<br>[`virtual_track/collect_adaptation.py`](../virtual_track/collect_adaptation.py)<br>[`virtual_track/collect_road.py`](../virtual_track/collect_road.py)<br>[`virtual_track/evaluate_model.py`](../virtual_track/evaluate_model.py)<br>[`virtual_track/road_failure_data.py`](../virtual_track/road_failure_data.py) |
| Blender 내부 시험 · In-process tests | [`virtual_track/tests/autonomous_checks.py`](../virtual_track/tests/autonomous_checks.py)<br>[`virtual_track/tests/blender_checks.py`](../virtual_track/tests/blender_checks.py)<br>[`virtual_track/tests/interactive_checks.py`](../virtual_track/tests/interactive_checks.py)<br>[`virtual_track/tests/modal_checks.py`](../virtual_track/tests/modal_checks.py)<br>[`virtual_track/tests/snapshot_checks.py`](../virtual_track/tests/snapshot_checks.py)<br>[`virtual_track/tests/ui_observer.py`](../virtual_track/tests/ui_observer.py) |
| 보정 검증과 데모 · Calibration and demo | [`agv_system/phase12/blender_check.py`](../agv_system/phase12/blender_check.py)<br>[`demo/course.py`](../demo/course.py)<br>[`team_tools/collision_lab/refine/render_extra.py`](../team_tools/collision_lab/refine/render_extra.py) |

## 2. 렌더러와 카메라를 통해 연동하는 파일 · In-process integration

다음 14개 파일은 위 모듈을 통해 Blender 장면을 만들거나 렌더링과 평가를 수행합니다. 이 파일에도 같은 라이선스를 적용합니다.

These 14 scripts use the modules above to build scenes, render frames or evaluate runs inside Blender. They carry the same license.

| 역할 · Role | 저장소 경로 · Paths |
|---|---|
| 장면과 비교 영상 · Scenes and comparisons | [`virtual_track/center_scene_index.py`](../virtual_track/center_scene_index.py)<br>[`virtual_track/collect_road_environments.py`](../virtual_track/collect_road_environments.py)<br>[`virtual_track/course_probes.py`](../virtual_track/course_probes.py)<br>[`virtual_track/render_reference_views.py`](../virtual_track/render_reference_views.py) |
| 가장자리와 분기 · Edges and junctions | [`virtual_track/edge_collect.py`](../virtual_track/edge_collect.py)<br>[`virtual_track/edge_feedback.py`](../virtual_track/edge_feedback.py)<br>[`virtual_track/edge_teach_capture.py`](../virtual_track/edge_teach_capture.py)<br>[`virtual_track/yellow_capture.py`](../virtual_track/yellow_capture.py)<br>[`virtual_track/yellow_junction_drive.py`](../virtual_track/yellow_junction_drive.py) |
| 카메라 주행 시험 · Camera trials | [`virtual_track/round4_collect.py`](../virtual_track/round4_collect.py)<br>[`virtual_track/round4_drive.py`](../virtual_track/round4_drive.py)<br>[`virtual_track/round4_render_check.py`](../virtual_track/round4_render_check.py)<br>[`virtual_track/round4_start_checks.py`](../virtual_track/round4_start_checks.py) |
| 동일 조건 주행 비교 · Paired runs | [`team_tools/collision_lab/refine/paired_drive.py`](../team_tools/collision_lab/refine/paired_drive.py) |

## 3. 공용 코드와 재배포 · Shared code and redistribution

- 이 저장소에는 프로젝트 전체에 적용하는 기본 라이선스가 없습니다. 별도로 실행되는 [PC 실행기](../demo/blender.py), [Blender 실행 도구](../virtual_track/launch.py), [모의 객체로 실행하는 시험](../virtual_track/tests/test_collision_lab.py)에는 이 문서로 라이선스를 부여하지 않습니다.
- 위 파일을 수정하거나 재배포할 때는 GPL에 따라 고지와 허가서 전문을 유지하고 변경 사실과 날짜를 표시하세요. 실행 형태로 배포할 때는 해당 소스 제공 등 제6조의 조건을 따르세요. README의 일반적인 사용 제한은 GPL이 부여한 권리를 제한하지 않습니다.
- 위 목록은 파일에 명시한 허가 범위를 보여 줍니다. 하나의 프로그램으로 결합하여 배포하면 결합물 전체에 적용되는 GPL 조건을 검토해야 합니다. [공용 기하 계산](../virtual_track/geometry.py), [주행 제어](../mobilenetv2_tools/jetank_ml/controller.py) 등 함께 사용하는 코드나 외부 자료의 배포 권한이 확인되지 않았다면 해당 결합물의 배포를 보류하세요. 파일을 별도 디렉터리에 두는 것만으로 적용 범위가 결정되지는 않습니다.

This repository has no default license. This notice grants no separate license to the standalone launchers or the mock test linked above. The general README terms do not restrict rights granted by the GPL.

When redistributing covered source, preserve the notices and include the license. Mark modifications and their dates. For non-source distributions, follow section 6, including its corresponding source requirements. The lists identify explicit file grants. If you distribute a combined program, check GPL compliance for the whole work, including shared modules. Confirm that you can distribute all required parts under compatible terms before distributing the combination.

[Blender 라이선스 안내 / Blender licensing](https://www.blender.org/about/license/) · [GPL v3 §§ 4–6](https://www.gnu.org/licenses/gpl-3.0.html#section4) · [SPDX](https://spdx.org/licenses/GPL-3.0-or-later.html)
