"""Field regressions for the controller included in the road-only upload."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "jetson_upload"))
import mat_drive


@pytest.fixture
def controller(monkeypatch):
    ctl = mat_drive.MatDrive({"steering_policy": "image_preview", "common_gain": 0.})
    frame = np.full((224, 224, 3), 160, dtype=np.uint8)
    ctl.frame_mask = np.ones((3, 56, 56), dtype=np.float32)
    ctl.frame_turn = 0.
    state = {"path": [], "chosen": None}
    monkeypatch.setattr(mat_drive, "visible_path", lambda *args: (state["path"], "stripe" if state["path"] else "track_lost"))
    monkeypatch.setattr(mat_drive, "boundary_only", lambda *args: False)
    monkeypatch.setattr(ctl.context, "observe", lambda *args: args[2] if state["chosen"] is None else state["chosen"])

    def follow(t, path, speed, chosen=None):
        state.update(path=path, chosen=chosen)
        return ctl.step(frame, speed, t + .026, t, np.zeros(frame.shape[:2], dtype=np.uint8))[0]

    return ctl, follow


@pytest.mark.parametrize("side", [-1., 1.])
@pytest.mark.parametrize("speed", [.40, 1.])
def test_visible_exit_precedes_recentering_and_uses_selected_branch(controller, side, speed):
    ctl, follow = controller
    # Near ink remains on the opposite half while the next corner opens.
    diffs = []
    for i in range(8):
        preview = [(112. - side * dx, y) for y, dx in
                   ((216,-24), (206,-24), (166,-18), (146,-8), (106,5+i),
                    (66,13+3*i), (36,26+4*i))]
        other = [(224. - x, y) for x, y in preview]
        pair = follow(3. + .05*i, other, speed, chosen=preview)
        if i < 2:
            assert pair is None
        elif pair:
            diffs.append((pair[1] - pair[0])*side/speed)
    # A neutral slow turn receives gentle advance; full slider needs a larger lead.
    assert max(diffs) > (.15 if speed == 1. else .025)
    assert max(pair) == pytest.approx(speed)
    assert ctl.choice["lateral_turn"] * side < 0. < ctl.choice["heading_turn"] * side
    assert ctl.choice["common_pwm_reduction"] == 0.
    assert ctl.choice["action"] == "image_preview"


def test_centered_straight_parallel_offset_and_far_discontinuity(controller):
    ctl, follow = controller
    rows = range(216, 35, -10)
    straight = [(112., y) for y in rows]
    for i in range(10):
        pair = follow(1. + .05*i, straight, 1.)
    assert pair == pytest.approx((1., 1.))
    # Real parallel offset gets a modest differential well before an image edge.
    parallel = [(84., y) for y in rows]
    for i in range(10):
        pair = follow(1.5 + .05*i, parallel, 1.)
    assert .02 < pair[1] - pair[0] < .24
    # Distant disconnected ink cannot command a sharp turn across a white gap.
    broken = [(112. if y >= 146 else 16., y) for y in rows]
    for i in range(8):
        pair = follow(2. + .05*i, broken, 1.)
    assert pair == pytest.approx((1., 1.))
    assert ctl.choice["preview_rows"][-1] >= 146


def test_stop_first_missing_frame_and_restart_from_zero(controller):
    ctl, follow = controller
    stripe = [(114., y) for y in range(216, 35, -10)]
    assert [bool(follow(1. + i*.05, stripe, 1.)) for i in range(5)] == [False, False, True, True, True]
    assert follow(1.25, [], 1.) is None and not ctl.path and ctl.target is None
    assert follow(1.30, stripe, 1.) is None
    assert follow(1.35, stripe, 1.) is None
    assert max(follow(1.40, stripe, 1.)) <= .14
    assert follow(1.62, stripe, 1.) is None and ctl.count == 1
    assert follow(1.67, stripe, 0.) is None

def test_subrow_between_trace_rows_keeps_observed_outer_band():
    from mat_context import branch_path
    raw = [(36., y) for y in (216, 206, 196, 186, 176, 166)]
    measured = [(201, 7., 35.), (196, 5., 34.), (191, 3., 33.), (181, 2., 32.)]
    left, _ = branch_path(raw, measured, 0)
    assert (2., 181) in left and mat_drive.row_x(left, 186.) == pytest.approx(2.5)
    assert mat_drive.row_x(left, 176.) is None
    right, _ = branch_path(raw, measured, 1)
    assert mat_drive.row_x(right, 181.) == 32. and mat_drive.row_x(right, 166.) == 36.

def test_near_horizontal_bend_requires_ink_across_scanline_jump():
    import cv2
    ctl = mat_drive.MatDrive({"steering_policy": "image_preview"})
    path = [(112., 216), (112., 176), (112., 146), (160., 136), (168., 116)]
    ink = np.zeros((224,224), dtype=np.uint8)
    assert ctl.preview_geometry(path, "stripe", 0., .05, [], ink)[-1]
    cv2.line(ink, (112,146), (160,136), 150, 7)
    assert not ctl.preview_geometry(path, "stripe", 0., .05, [], ink)[-1]


def test_low_speed_respects_established_current_image_turn(controller):
    ctl, follow = controller
    stripe = [(112., y) for y in range(216, 35, -10)]
    ctl.frame_turn = .32
    for i in range(14):
        pair = follow(2.+i*.05, stripe, .4)
    assert pair and pair[1] > pair[0]
    assert ctl.choice["turn"] == pytest.approx(ctl.choice["baseline_turn"])
