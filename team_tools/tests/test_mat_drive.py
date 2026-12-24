from pathlib import Path
import sys
import numpy as np
import cv2
import pytest
sys.path[:0]=[str(Path(__file__).resolve().parents[1]),str(Path(__file__).resolve().parents[1]/"jetson_upload")]
from mat_drive import MatDrive
from qualify_mat_speed import qualify


def frame(x,y):
    bgr=np.full((224,224,3),190,np.uint8)
    cv2.line(bgr,(x,223),(y,55),(15,15,15),11)
    mask=cv2.resize(bgr[:,:,0],(56,56))<150
    return bgr,np.stack((~mask,mask,np.zeros_like(mask))).astype(np.float32)


@pytest.mark.parametrize("mirror",[False,True])
def test_outward_visible_stripe_can_reverse_bad_preview_and_clear_state(mirror):
    ctl=MatDrive({"track_probability":.6})
    for n in range(13):
        x=110-7*n;y=max(2,x-75)
        if mirror:x,y=223-x,223-y
        bgr,ctl.frame_mask=frame(x,y);ctl.frame_turn=.85 if mirror else -.85
        t=1.+n*.06
        pair,_=ctl.step(bgr,.65,t+.025,t)
        if n<2: assert pair is None
    assert pair and ((pair[0]>pair[1])==mirror) and max(pair)>.40
    assert ctl.step(np.full_like(bgr,130),.65,t+.085,t+.06)[0] is None
    assert ctl.count==0 and not ctl.path
    for j in range(3):
        u=t+.12+j*.06
        cmd=ctl.step(bgr,.40,u+.02,u)[0]
        assert bool(cmd)==(j==2)


def test_pwm_range_stale_and_speed_zero():
    ctl=MatDrive({"track_probability":.6});bgr,ctl.frame_mask=frame(112,112);ctl.frame_turn=0.
    for i in range(3):pair=ctl.step(bgr,.75,1.02+i*.06,1.+i*.06)[0]
    assert pair==pytest.approx((.75,.75))
    assert max(ctl.step(bgr,.40,1.20,1.18)[0])<=.40
    assert ctl.step(bgr,0.,1.26,1.24)[0] is None
    assert ctl.step(bgr,.75,2.4,2.)[0] is None


def report(pwm,passed=True,uid="one"):
    keys="six_laps straight_actual_pwm uninterrupted merge_to_next_corner ten_off_track stop_and_restart visible_mean_below_13".split()
    return dict(physical=True,pwm=pwm,model_sha256="M",controller_sha256="C",run_ids=[uid],physical_criteria=dict.fromkeys(keys,passed),adoption_criteria_met=passed)


def test_speed_ladder_needs_contiguous_fresh_evidence():
    assert qualify([report(.40),report(.45,False,"two")])["highest_contiguous_pass_pwm"]==.40
    assert qualify([report(.40,False)])["highest_contiguous_pass_pwm"] is None
    for r in ([report(.45)],[report(.40),report(.45)],[report(.40),report(.50,uid="new")],
              [report(.40,False),report(.45,uid="new")],[report(.40),dict(report(.45,uid="new"),controller_sha256="other")]):
        with pytest.raises(ValueError): qualify(r)

def test_concurrent_ink_uses_only_the_submitted_frame():
    from auto_track import image_stripe
    ctl=MatDrive({"track_probability":.6})
    try:
        left,_=frame(90,40)
        right,_=frame(134,184)
        for image in (left,right):
            before=image.copy()
            strength,milliseconds=ctl.start_ink(image).result(timeout=3)
            np.testing.assert_array_equal(strength,image_stripe(image))
            np.testing.assert_array_equal(image,before)
            assert milliseconds>=0
    finally:ctl.close()
    assert ctl.ink_worker is None


def test_later_speed_requires_an_independent_lap_level_for_the_same_frozen_artifact():
    high=report(.45,True,"two")
    high["adoption_criteria_met"]=False
    high["simulation_laps_and_merge"]=True
    high["physical_criteria"]["ten_off_track"]=False
    assert qualify([report(.40),high])["highest_contiguous_pass_pwm"]==.45
    high["physical_criteria"]["straight_actual_pwm"]=False
    assert qualify([report(.40),high])["highest_contiguous_pass_pwm"]==.40

def test_full_collection_uses_sustained_zero_pwm(monkeypatch):
    import importlib.util
    from types import SimpleNamespace

    monkeypatch.setitem(sys.modules, "drive_hardware", SimpleNamespace(MaskRunner=None, _build_core=None))
    path = Path(__file__).resolve().parents[1] / "jetson_upload/mat_runtime.py"
    spec = importlib.util.spec_from_file_location("tested_mat_runtime", path)
    runtime = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runtime)
    counts = [0, 0, 4]
    collected = []
    enabled = [True]
    clock = iter((6., 6.137))
    def full(generation):
        collected.append(generation)
        counts[2] = 0
    monkeypatch.setattr(runtime, "gc", SimpleNamespace(isenabled=lambda:enabled[0], get_threshold=lambda:(700,10,10),
                                                       get_count=lambda:counts, collect=full))
    monkeypatch.setattr(runtime, "time", SimpleNamespace(monotonic=lambda:next(clock)))
    ctl = SimpleNamespace()
    for moving, sent in ((True,1.),(False,2.),(False,2.5)):
        assert runtime.collect_at_rest(ctl,moving,sent) == 0.
    counts[2] = 10
    for moving,sent in ((True,3.),(False,4.),(False,4.4),(True,4.41),(False,5.)):
        assert runtime.collect_at_rest(ctl,moving,sent) == 0.
    enabled[0] = False
    assert runtime.collect_at_rest(ctl,False,5.6) == 0.
    enabled[0] = True
    assert runtime.collect_at_rest(ctl,False,6.) == pytest.approx(137.)
    assert runtime.collect_at_rest(ctl,False,7.) == 0.
    assert collected == [2]


@pytest.mark.parametrize("side", [1., -1.])
def test_parallel_offset_reduces_only_the_inner_track_after_persistence(side):
    ctl = MatDrive({"track_probability": .6})
    x = int(112 - 75 * side)
    bgr, ctl.frame_mask = frame(x, x)
    ctl.frame_turn = .6 * side
    commands = []
    for i in range(32):
        t = 1. + i * .05
        pair, _ = ctl.step(bgr, .4, t + .02, t)
        if pair:
            inner, outer = pair if side == 1 else pair[::-1]
            commands.append((t, inner, outer, ctl.choice["offset_inner_reduction"]))
    assert all(trim == 0 for t, _, _, trim in commands if t < 1.68)
    assert commands[-1][3] * side > .30
    assert commands[-1][1] < commands[0][1] - .04
    assert commands[-1][2] == pytest.approx(commands[0][2])
    centered, ctl.frame_mask = frame(112, 112)
    ctl.step(centered, .4, 2.62, 2.60)
    assert ctl.choice["offset_inner_reduction"] == 0 and ctl.offset_since is None
    assert ctl.step(bgr, .4, 3., 2.60)[0] is None
    assert ctl.preview_entry is None


@pytest.mark.parametrize("side", [1., -1.])
def test_preview_needs_growing_curvature_on_a_continuous_stripe(monkeypatch, side):
    import mat_drive
    ctl = MatDrive({"track_probability": .6})
    image = np.zeros((224, 224, 3), dtype=np.uint8)
    strength = image[:, :, 0]
    ctl.frame_turn = 0.
    path = []
    monkeypatch.setattr(mat_drive, "visible_path", lambda *args: (path, "stripe"))
    for i in range(11):
        t = 1. + .05*i
        # Two distant scanlines peel away from an unchanged foreground tangent.
        path = [(112. - side * dx, y) for y, dx in
                ((216, 0), (186, 0), (146, 0), (86, 12), (56, 23 + 2*i), (36, 26 + 2*i))]
        pair, _ = ctl.step(image, .4, t+.02, t, strength)
        if i == 2:
            assert pair == pytest.approx((.4, .4)) and not ctl.choice["early_bend"]
    assert ctl.choice["early_bend"] and (pair[1] - pair[0]) * side > .04
    # A diagonal straight also changes x with distance, but has no curvature.
    path = [(112. - side * (186-y)*.25, y) for y in (216, 186, 146, 86, 56, 36)]
    ctl.step(image, .4, 1.57, 1.55, strength)
    assert not ctl.choice["early_bend"] and ctl.preview_entry is None
    # Curvature on the wrong half can belong to the branch at a junction.
    # Both distant rows must still describe an exit into the proposed turn.
    for i in range(8):
        t = 1.60 + .05*i
        path = [(112. + side * (60. - dx), y) for y, dx in
                ((216, 0), (186, 0), (146, 0), (86, 12), (56, 23 + 2*i), (36, 33))]
        ctl.step(image, .4, t+.02, t, strength)
        assert not ctl.choice["early_bend"]
    path = []
    assert ctl.step(image, .4, 2.02, 2., strength)[0] is None
