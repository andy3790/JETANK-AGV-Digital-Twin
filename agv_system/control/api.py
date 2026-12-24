"""v1.1 control boundary. All times are integer milliseconds on one AGV clock."""

from dataclasses import dataclass
from enum import StrEnum
from typing import Literal


class State(StrEnum):
    BOOT = "BOOT"
    STANDBY = "STANDBY"
    MANUAL_READY = "MANUAL_READY"
    MANUAL_ACTIVE = "MANUAL_ACTIVE"
    AUTO_READY = "AUTO_READY"
    AUTO_ACQUIRE = "AUTO_ACQUIRE"
    AUTO_ACTIVE = "AUTO_ACTIVE"
    AUTO_LOCAL = "AUTO_LOCAL"
    STOPPING = "STOPPING"
    BLOCKED = "BLOCKED"
    LINK_LOST = "LINK_LOST"
    STOP_LOCKED = "STOP_LOCKED"
    FAULT = "FAULT"

    @property
    def mode(self) -> str:
        return self.value.split("_")[0] if self.startswith(("AUTO_", "MANUAL_")) else "NONE"


@dataclass(frozen=True)
class BootReport:
    """Trusted startup checks, including the initial zero API response and lock read."""
    locked: bool | None
    checks_ok: bool
    zero_confirmed: bool
    interrupted_run_id: str | None = None


@dataclass(frozen=True)
class Connected:
    connection_id: str


@dataclass(frozen=True)
class Disconnected:
    connection_id: str


@dataclass(frozen=True)
class Message:
    """Authenticated, device-filtered input. The FSM never retains the caller's dict."""
    topic: Literal["cmd/control", "cmd/stop", "cmd/manual", "link/echo"]
    payload: dict
    retained: bool = False


@dataclass(frozen=True)
class Observation:
    """One inference. Identifiers are sampled before inference, never at completion."""
    boot_id: str
    run_id: str
    mission_id: str
    drive_epoch: int
    frame_id: int
    capture_ms: int
    path_ok: bool
    sensor_ok: bool = True
    collision_state: str = "NOT_AVAILABLE"
    segment_confirmed: bool = False
    arrived_checkpoint_id: str | None = None


@dataclass(frozen=True)
class ViewFrame:
    boot_id: str
    frame_id: int
    capture_ms: int


@dataclass(frozen=True)
class Fault:
    reason: str


@dataclass(frozen=True)
class Obstacle:
    """Locally confirmed obstacle, including during manual motion."""


@dataclass(frozen=True)
class ChecksPassed:
    """Local attestation of cleared causes and successful recheck for RESET."""


@dataclass(frozen=True)
class StopReply:
    stop_id: str
    result: Literal["stop_returned", "already_stopped", "failed"]
    verified: bool = False


@dataclass(frozen=True)
class LockResult:
    request_id: str
    ok: bool


Input = (BootReport | Connected | Disconnected | Message | Observation | ViewFrame
         | Fault | Obstacle | ChecksPassed | StopReply | LockResult)


@dataclass(frozen=True, kw_only=True)
class VerifiedMockSegment:
    """Test fixture attesting local safety checks for exactly one approved mission."""
    run_id: str
    mission_id: str
    environment_id: str
    map_version: str
    segment_id: str
    checkpoint_id: str
    profile_id: str
    max_pwm: float
    max_silence_ms: int
    mission_timeout_ms: int
    braking_ms: int
    is_destination: bool


@dataclass(frozen=True)
class Tick:
    boot_id: str
    connection_id: str
    tick_id: int
    state_rev: int
    drive_epoch: int


@dataclass(frozen=True)
class Status:
    boot_id: str
    connection_id: str | None
    session_id: str | None
    state: State
    state_rev: int
    drive_epoch: int
    mode: str
    pending_mode: str | None
    run_id: str | None
    environment_id: str | None
    map_version: str | None
    mission_id: str | None
    segment_id: str | None
    loss_policy: str
    link_state: str
    authority: str
    link_ok: bool
    remaining_local_ms: int
    manual_armed: bool
    last_manual_seq: int
    inhibits: tuple[str, ...]
    motor_output: str
    capabilities: tuple[str, ...]
    collision_state: str
    last_command_id: str | None
    physical_stop: str = "UNKNOWN"


@dataclass(frozen=True)
class Permit:
    """Upper bound for exactly one sample, never a hardware enable."""
    boot_id: str
    run_id: str
    mission_id: str | None
    drive_epoch: int
    state: State
    max_pwm: float
    issued_ms: int
    expires_ms: int
    frame_id: int | None = None
    seq: int | None = None
    throttle: float | None = None
    steering: float | None = None
    mock_motion: str | None = None


@dataclass(frozen=True)
class StopRequest:
    stop_id: str
    drive_epoch: int
    requested_ms: int
    deadline_ms: int


@dataclass(frozen=True)
class LockWrite:
    request_id: str
    locked: bool


@dataclass(frozen=True)
class Ack:
    boot_id: str
    connection_id: str | None
    session_id: str | None
    command_id: str
    result: str
    reason: str
    state: State
    state_rev: int
    drive_epoch: int


@dataclass(frozen=True)
class Record:
    event_id: str
    boot_id: str
    run_id: str | None
    environment_id: str | None
    map_version: str | None
    mission_id: str | None
    state_rev: int
    drive_epoch: int
    type: str
    reason: str
    occurred_ms: int


@dataclass(frozen=True)
class Result:
    status: Status
    permit: Permit | None
    stop: StopRequest | None
    lock_write: LockWrite | None
    tick: Tick | None
    acks: tuple[Ack, ...]
    records: tuple[Record, ...]
    drops: tuple[str, ...]
