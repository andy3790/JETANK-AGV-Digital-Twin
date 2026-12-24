"""Closed v1.1 message shapes for the FSM side of the adapter."""

from .api import VerifiedMockSegment


def identifier(value):
    return isinstance(value, str) and bool(value.strip())


def uint(value):
    return type(value) is int and value >= 0


def positive(value):
    return uint(value) and value > 0


def number(value, low=0):
    # Reject bool, NaN and infinities. No conversion of unbounded JSON integers.
    return type(value) in (int, float) and low <= value <= 1


def pwm(value):
    return number(value) and value > 0


def validate_mock(segment):
    if segment is None:
        return
    if (not isinstance(segment, VerifiedMockSegment)
            or not all(identifier(getattr(segment, key)) for key in (
                "run_id", "mission_id", "environment_id", "map_version",
                "segment_id", "checkpoint_id", "profile_id"))
            or not pwm(segment.max_pwm)
            or type(segment.is_destination) is not bool
            or not positive(segment.braking_ms)
            or not positive(segment.max_silence_ms)
            or not positive(segment.mission_timeout_ms)
            or min(segment.max_silence_ms, segment.mission_timeout_ms) <= segment.braking_ms):
        raise ValueError("invalid verified mock segment")


_LINK = {"boot_id", "connection_id", "session_id", "tick_id"}
_CONTROL = _LINK | {"op", "command_id", "expected_rev"}
_MANUAL = _LINK | {"run_id", "drive_epoch", "seq", "deadman",
                   "throttle", "steering", "view_frame_id"}
_CHECKPOINT = {"segment_id", "checkpoint_id", "map_version", "profile_id",
               "max_silence_ms", "mission_timeout_ms"}
_EXTRA = {
    "CLAIM": set(),
    "RELEASE": set(),
    "RESET": set(),
    "OPEN_RUN": {"run_id", "environment_id", "map_version"},
    "END_RUN": {"run_id"},
    "SET_MODE": {"run_id", "mode"},
    "START_AUTO": {"run_id", "mission_id", "task", "max_pwm", "loss_policy"},
}


def validate(topic, data):
    """Return a rejection reason, or None. Only primitive JSON values pass."""
    if type(data) is not dict:
        return "BAD_PAYLOAD"
    op = data.get("op")
    if topic == "cmd/stop":
        if op not in ("STOP", "LOCK_STOP"):
            return "BAD_PAYLOAD"
        # Optional routing context can be stale. It must never gate a stop.
        keys = {"op", "command_id", "reason"} | ((_LINK | {"expected_rev"}) & data.keys())
    elif topic == "cmd/control":
        if not identifier(op) or op not in _EXTRA:
            return "BAD_PAYLOAD"
        keys = _CONTROL | _EXTRA[op]
        if op == "RESET" and "confirm_unlock" in data:
            keys.add("confirm_unlock")
        if op == "START_AUTO" and data.get("loss_policy") == "TO_CHECKPOINT":
            keys.update(_CHECKPOINT)
    elif topic == "link/echo":
        keys = _LINK
    elif topic == "cmd/manual":
        keys = _MANUAL
        if "mock_motion" in data:
            if (data["mock_motion"] not in ("forward", "back", "left", "right")
                    or data.get("deadman") is not True or not pwm(data.get("throttle"))
                    or data.get("steering") != 0):
                return "BAD_PAYLOAD"
            keys = keys | {"mock_motion"}
    else:
        return "BAD_PAYLOAD"
    if keys != data.keys():
        return "BAD_PAYLOAD"
    for key, value in data.items():
        if key in ("tick_id", "expected_rev", "drive_epoch", "view_frame_id"):
            valid = uint(value)
        elif key in ("seq", "max_silence_ms", "mission_timeout_ms"):
            valid = positive(value)
        elif key in ("confirm_unlock", "deadman"):
            valid = type(value) is bool
        elif key == "map_version" and op == "OPEN_RUN" and value is None:
            valid = True
        elif key in ("throttle", "steering", "max_pwm"):
            if not number(value, -1 if key == "steering" else 0):
                return "OUT_OF_RANGE"
            valid = True
        else:
            valid = identifier(value)
        if not valid:
            return "BAD_PAYLOAD"
    return None
