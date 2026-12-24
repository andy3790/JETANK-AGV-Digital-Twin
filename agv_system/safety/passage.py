"""Offline V6 observations. No PWM conversion, model loading or motor access."""

from dataclasses import dataclass
from enum import StrEnum
import json
from pathlib import Path

import numpy as np

from agv_system.control.protocol import uint
from agv_system.edge import Frame
from agv_system.missions import Leg
from mobilenetv2_tools.jetank_ml.motion import candidates, names


class Collision(StrEnum):
    NOT_AVAILABLE = "NOT_AVAILABLE"
    STALE = "STALE"
    UNKNOWN = "UNKNOWN"
    BLOCKED = "BLOCKED"
    CLEAR = "CLEAR"


_contract = Path(__file__).resolve().parents[2] / "mobilenetv2_tools/configs/contract_motion_v6.json"
_spec = json.loads(_contract.read_text(encoding="utf-8"))
_ids = tuple(names(_spec))
CRUISE, SLOW = "v160_w+000", "v080_w+000"


@dataclass(frozen=True)
class Passage:
    """Immutable result of one inference, in contract candidate order."""
    leg: Leg
    frame_id: int
    capture_ms: int
    speed_mps: float | None
    yaw_rate_rps: float | None
    states: tuple[str, ...]


def _valid_ego(speed, yaw):
    return (type(speed) in (float, int) and 0 <= speed <= .25
            and type(yaw) in (float, int) and -2.5 <= yaw <= 2.5)


def predict_passage(experiment, frame: Frame, leg: Leg, *, speed_mps, yaw_rate_rps) -> Passage | None:
    """Run outside the control loop, with ego values sampled for this frame."""
    if experiment is None:
        return None
    states = ()
    if frame.boot_id == leg.boot_id and _valid_ego(speed_mps, yaw_rate_rps):
        try:
            # Use the approved classifier and check its candidate order, ego and logits.
            # Keep torch out of the virtual control loop and the 4C regression.
            from agv_system.collision.model import decisions
            out = experiment.predict(frame.bgr, speed_mps=speed_mps, yaw_rate_rps=yaw_rate_rps)
            expected = candidates(_spec, (speed_mps, yaw_rate_rps))[None]
            decoded = decisions(out["collision_logits"], _spec)
            if (decoded.shape == (1, 16) and np.array_equal(out["motions"], expected)
                    and np.array_equal(out["states"], decoded)):
                states = tuple(decoded[0].tolist())
        except Exception:
            # An installed but failing detector cannot fall back to NOT_AVAILABLE.
            states = ()
    return Passage(leg, frame.frame_id, frame.capture_ms, speed_mps, yaw_rate_rps, states)


def assess(passage: Passage | None, leg: Leg, frame_id: int, capture_ms: int,
           now_ms: int, candidate_id: str) -> Collision:
    if passage is None:
        return Collision.NOT_AVAILABLE
    if not isinstance(passage, Passage):
        return Collision.UNKNOWN
    if (not isinstance(passage.leg, Leg) or not uint(passage.leg.drive_epoch)
            or passage.leg != leg or not uint(passage.frame_id) or not uint(passage.capture_ms)
            or not uint(frame_id) or not uint(capture_ms) or not uint(now_ms)
            or (passage.frame_id, passage.capture_ms) != (frame_id, capture_ms)
            or not 0 <= now_ms - capture_ms < 200):
        return Collision.STALE
    if (not _valid_ego(passage.speed_mps, passage.yaw_rate_rps)
            or candidate_id not in _ids or type(passage.states) is not tuple
            or len(passage.states) != len(_ids)
            or not all(type(x) is str and x in _spec["states"] for x in passage.states)):
        return Collision.UNKNOWN
    return Collision(passage.states[_ids.index(candidate_id)].upper())
