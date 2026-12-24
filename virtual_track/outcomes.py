"""Korean explanations shared by the Collision Lab notebook and simulation reports."""
from collections import Counter
from html import escape

ENDINGS = {
    "goal_reached": ("코스 완주", "모든 관문을 순서대로 통과하고 차체 중심이 결승선을 지났습니다."),
    "safe_stop": ("차단 앞 정지 성공", "정지 시험에서 접근 후 차단물 앞 20cm 이내에서 충돌 위험으로 정지 상태를 1초 유지했습니다."),
    "wrong_branch": ("막힌 길 선택", "열린 쪽으로 진입하지 못했습니다. 접촉은 별도로 집계합니다."),
    "missed_gate": ("관문 이탈", "정해진 통로나 복귀 지점을 벗어났습니다."),
    "lap_complete": ("한 바퀴 완료", "순진행 거리가 한 바퀴 이상이고 서로 다른 경로 구간의 99% 이상을 지났습니다. 충돌 기록은 별개입니다."),
    "time_limit": ("시간 종료", "설정한 가상 주행 시간을 채웠습니다. 완주나 장애물 통과를 뜻하지 않습니다."),
    "stalled": ("이동 정체", "출발하거나 누적 이동 거리가 직전 기준보다 1cm 이상 늘 때마다 타이머가 초기화됩니다. 기본 8초간 갱신이 없었습니다. 제자리 회전은 이동 거리에 포함되지 않습니다."),
    "no_route_progress": ("새 구간 진행 없음", "기본 8초 동안 새로 통과한 경로 구간이 약 1cm만큼 늘지 않았습니다. 정지, 왕복, 경로 이탈을 확인하세요."),
    "line_lost": ("본선 소실", "선이나 본선을 연속으로 확인하지 못했습니다. 가림이나 급커브, 출발 방향을 확인하세요."),
    "off_track": ("경로 이탈", "허용된 선과 차체 중심 간 거리를 넘었습니다. 우회 중에도 편차와 이탈 횟수는 기록합니다."),
    "collision": ("접촉 종료", "차체가 물체와 접촉해 종료했습니다. 복구 모드도 재접촉하거나 복구 조건이 부족하면 종료합니다."),
    "recovery_failed": ("우회·복구 중단", "우회 또는 복구 단계의 시간 제한을 넘었거나 후진 후 도로를 확인하지 못했습니다."),
    "error": ("실행 오류", "실행 중 예외가 발생했습니다. 결과 폴더의 로그와 오류 메시지를 확인하세요."),
    "user_stopped": ("사용자 중단", "미리보기에서 자동 주행을 정지했습니다."),
    "application_exit": ("프로그램 종료", "미리보기를 종료했습니다."),
    "preview_stopped": ("미리보기 중단", "실시간 화면을 멈췄습니다."),
    "reset_home": ("시작점 복귀", "차체 위치를 초기화했습니다."),
    "manual_capture": ("수동 촬영", "장면 촬영으로 전환했습니다."),
    "manual_move": ("수동 이동", "차체 위치를 직접 바꿨습니다."),
    "manual_motor_control": ("수동 제어", "가상 모터를 직접 조작했습니다."),
    "keyboard_control": ("키보드 조작", "키보드 조작으로 전환했습니다."),
    "cancelled": ("실행 중단", "완료 전에 실행을 중단했습니다. 주행 성능에 포함하지 마세요."),
}
REASONS = {
    "head_blocked": "전진 후보 모두 미허용 · 충돌 위험 우세",
    "head_unknown": "전진 후보 모두 미허용 · 판단 불명 우세",
    "no_safe_turn": "허용된 전진 후보 중 필요한 조향 방향이 없음",
    "no_observable_clear_candidate": "충돌·속도·조향 조건을 함께 만족하는 동작 없음",
    "road_confirm": "본선 연속 3장 확인 중",
    "road_lost": "본선 인식 대기",
    "road_not_visible_search_required": "도로가 보이지 않음",
    "no_observable_forward_waypoint": "관측된 전방 목표점 없음",
    "pivot_time_budget_exhausted": "제자리 회전 시간 한도",
    "pivot_angle_budget_exhausted": "제자리 회전 각도 한도",
    "pivot_direction_reversal_without_progress": "전진 없이 제자리 회전 방향 전환",
    "contact_brake": "접촉 직후 제동",
    "contact_settle": "후진 뒤 정지 및 본선 재확인",
    "maneuver_limit": "우회·후진 시간 한도",
    "invalid_output": "모델 출력 규격 오류",
    "non_finite_prediction": "예측에 유효하지 않은 수치 포함",
    "invalid_output_shape": "모델 출력 크기 오류",
    "invalid_motion_input": "후보 속도 또는 현재 속도 오류",
    "invalid_speed_limit": "속도 한도 오류",
    "invalid_motion_mask": "동작 선택 조건 오류",
    "implausible_pixel_waypoints": "목표점이 허용 화면 범위를 벗어남",
    "implausible_waypoints": "목표점이 허용 범위를 벗어남",
    "legacy_blocked": "초기 이진 모델의 차단 판정",
    "legacy_point_outside_image": "초기 모델의 목표점이 화면을 벗어남",
    "legacy_point_not_forward": "초기 모델의 목표점이 전방에 없음",
    "invalid_ground_waypoint": "바닥 목표점 계산 실패",
    "motion_supervisor_required": "동작 감독기 없음",
    "invalid_ego_motion_observation": "차체 속도 관측 오류",
}
PHASES = {
    "follow":"본선 추종", "brake":"접촉 제동", "back":"후진", "settle":"정지 후 확인",
    "out":"옆으로 진입", "align":"방향 정렬", "along":"옆으로 진행",
    "return":"본선으로 복귀 중", "resumed":"본선 조향 재개",
}


def diagnostics(rows):
    stops = [r for r in rows if r["command"]["action"]=="stop"]
    tail = []
    for row in reversed(rows):
        if row["command"]["action"] != "stop":
            break
        tail.append(row["command"]["reason"])
    causes = Counter(r["command"]["reason"] for r in stops)
    recent = Counter(tail).most_common(1)
    return dict(stop_reasons=dict(causes), final_stop_frames=len(tail),
                final_stop_reason=recent[0][0] if recent else None,
                last_command_reason=rows[-1]["command"]["reason"] if rows else None)


def stop_text(report):
    reason = report.get("final_stop_reason")
    if reason:
        return f'{REASONS.get(reason,reason)} · 마지막 연속 정지 {report["final_stop_frames"]}장'
    if report["termination"]=="stalled":
        return "제자리 회전 및 이동 기록 확인"
    return "—"


def guide():
    def rows(items):
        return "".join(f"<tr><td><code>{escape(k)}</code></td><td>{escape(v)}</td></tr>" for k,v in items)
    return ("<details><summary><b>주행 종료 코드와 정지 사유 보기</b></summary>"
            "<p>가상 시간 기준입니다. 종료 코드는 시험을 끝낸 조건이고, 정지 사유는 개별 프레임에서 멈춘 이유입니다.</p>"
            "<table>"+rows((k, title+" · "+memo) for k,(title,memo) in ENDINGS.items())+"</table>"
            "<p>접촉 후 복구해도 충돌로 집계합니다. 통과 확인은 차체가 물체 너머로 나아가 경로 위에 있는지 별도로 검사한 결과입니다.</p><h4>정지 명령</h4><table>"+rows(REASONS.items())+"</table>"
            "<h4>주행 단계</h4><table>"+rows(PHASES.items())+"</table></details>")


def explain(report):
    code = report.get("termination") or "cancelled"
    title = ENDINGS.get(code,(code,""))[0]
    stop_list = " · ".join(f"{REASONS.get(k,k)} {n}장" for k,n in report.get("stop_reasons",{}).items())
    comparison = "<h3>도로 추종 단독 비교 · 충돌 헤드 판정 제외</h3>" if report.get("avoidance")=="road_only" else ""
    return (comparison + f'<h2>{escape(title)} ({escape(code)})</h2>'
            f'<p>종료 직전 정지 사유　{escape(stop_text(report))}</p>'
            f'<p>전체 정지 명령　{escape(stop_list or "없음")}</p>')
