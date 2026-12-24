"""Operator strings only. Keep protocol enums unchanged on both devices."""

STATES = {
    "OFFLINE": "연결 대기", "BOOT": "초기화 중", "STANDBY": "대기 중",
    "MANUAL_READY": "수동 준비", "MANUAL_ACTIVE": "수동 주행",
    "AUTO_READY": "자동 준비", "AUTO_ACQUIRE": "주행선 탐색",
    "AUTO_ACTIVE": "자동 주행", "AUTO_LOCAL": "자체 주행",
    "STOPPING": "정지 중", "BLOCKED": "주행 제한", "LINK_LOST": "제어 연결 끊김",
    "STOP_LOCKED": "정지 잠금", "FAULT": "장치 오류",
}

ACTIONS = {
    "CLAIM": "제어권 받기", "RELEASE": "제어권 반납", "STOP": "정지",
    "OPEN_RUN": "작업 시작", "END_RUN": "작업 종료", "SET_MODE": "모드 전환",
    "START_AUTO": "자동 주행 시작", "RESET": "상태 복구", "CLOSE": "화면 닫기",
    "COMMAND": "제어 요청", "LOCK_STOP": "정지 잠금",
}

RESULTS = {
    "WAITING": "응답 대기", "ACCEPTED": "접수됨", "APPLIED": "적용 완료",
    "REJECTED": "거절됨", "UNCONFIRMED": "응답 미확인", "ABORTED": "중단됨",
    "BAD_SESSION": "제어권을 다시 확인하세요", "STALE_TICK": "요청 시간 초과",
    "REV_MISMATCH": "차량 상태 변경", "BUSY": "처리 중", "WRONG_STATE": "현재 상태에서 실행 불가",
    "STOP_UNCONFIRMED": "정지 미확인", "CHECK_REQUIRED": "장치 점검 필요",
    "UNLOCK_REQUIRED": "정지 잠금 해제 필요", "BAD_RUN": "작업 정보 불일치",
    "BAD_PAYLOAD": "잘못된 명령", "UNSUPPORTED_CAPABILITY": "지원하지 않는 기능",
    "ID_CONFLICT": "중복 요청", "OUT_OF_RANGE": "허용 범위 초과",
    "OPERATOR_STOP": "운전자 정지", "GUI_INACTIVE": "제어 화면 비활성",
    "VIDEO_STALE": "영상 지연", "TIMEOUT": "시간 초과", "TRACK_LOST": "주행선 이탈",
    "TRACK_NOT_ACQUIRED": "주행선 미검출", "LINK_LOST": "제어 연결 끊김",
}


def feedback(op, result, reason=None):
    text = RESULTS.get(reason) or RESULTS.get(result, "응답 확인 필요")
    return ACTIONS.get(op, "제어 요청") + " · " + text


def sync_text(storage):
    if storage.get("error"):
        return "저장소 확인 필요"
    stats = storage.get("rpi")
    if not stats:
        return "동기화 상태 확인 중"
    cloud = stats.get("cloud")
    count = stats["pending_count"]
    if not cloud:
        message = "자동 전송 꺼짐"
    elif cloud.get("warning") or stats.get("warnings"):
        code = cloud.get("warning") or next(iter(stats["warnings"]))
        message = {"OFFLINE": "인터넷 재연결 대기", "AUTH": "접근 권한 확인 필요",
                   "CONFIG": "연동 설정 확인 필요", "QUOTA": "할당량 초과",
                   "ID_CONFLICT": "기록 불일치", "ATTACHMENT_HELD": "첨부 보류"}.get(code, "재확인 대기")
    elif not count:
        message = "동기화 완료" if stats.get("last_confirmed_at") else "전송할 기록 없음"
    else:
        message = "전송 중" if cloud["busy"] else "전송 대기"
    return f"Firebase  ·  {message}  ·  미전송 {count}건"
