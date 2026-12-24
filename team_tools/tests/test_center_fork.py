"""Foreground-arm association and signed, current-frame center correction."""
from pathlib import Path
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "jetson_upload"))
from mat_context import branch_path
from mat_drive import BottomHistory, CornerReverse, MatDrive, bottom_contact


PROFILE = dict(steering_policy="bottom_center", verified_fork_bottom=True,
               confirmed_fork_reverse=True, inner_reverse_assist=True, center_return_gain=.12)


def fork_image(mirror=False, merge=False):
    image = np.full((224,224,3), 184, np.uint8)
    rows = list(range(211, 160, -5))
    def arm(y):
        return max(3, round(13. - .28*(223-y)))
    def reflect(x):
        return 223-x if mirror else x
    for delta in (0, 42):
        points = [(reflect(arm(y)+delta),y) for y in range(223,149,-1)]
        cv2.polylines(image,[np.array(points,np.int32)],False,(37,37,37),9)
    if merge:
        xs = sorted([reflect(arm(223)-4), reflect(arm(223)+46)])
        image[218:,xs[0]:xs[1]+1] = 37
    pairs = [(y,*sorted((reflect(arm(y)),reflect(arm(y)+42)))) for y in rows]
    raw = [(float(reflect(arm(216)+42)),216)] + [(float(reflect(arm(y))),y) for y in rows]
    return image, raw, pairs, int(mirror)


@pytest.mark.parametrize("mirror",[False,True])
def test_near_split_traces_only_the_selected_arm_to_the_last_row(mirror):
    image, raw, pairs, side = fork_image(mirror)
    ctl = MatDrive(PROFILE)
    ctl.context.alternatives = pairs
    ctl.context.split_side = side
    ctl.context.fork_route = "red_approach"
    chosen, _ = branch_path(raw,pairs,side,trace_bottom=True)
    assert chosen[0] == (pairs[0][1+side],211)
    old, _ = branch_path(raw,pairs,side)
    assert old[0] == raw[0]
    span, route, state = ctl.measured_bottom(image,chosen,1.)
    assert route == ("red_approach",side) and state == "separate_fork"
    target = 210 if mirror else 13
    assert abs(sum(span)/2-target) <= 1.
    assert abs(sum(bottom_contact(image,old))/2-target) > 35.
    merged = fork_image(mirror,merge=True)[0]
    assert ctl.measured_bottom(merged,chosen,1.05) == (None,None,"fork_bottom_unresolved")
    ctl.close()


@pytest.mark.parametrize("sign",[-1,1])
def test_short_history_uses_real_elapsed_time_same_arm_and_observed_return(sign):
    track = BottomHistory()
    arm = ("red_approach",0)
    for t in [1.,1.04,1.085]:
        track.observe(arm,t,sign*25.)
        assert track.center_turn(.12) == 0.
    track.observe(arm,1.122,sign*25.)
    assert 0. < sign*track.center_turn(.12) <= .12
    track.observe(arm,1.16,sign*21.)
    assert track.center_turn(.12) == 0.
    for change,t in [(("red_approach",1),1.19),(("red_approach",1),1.42)]:
        assert track.observe(change,t,sign*25.) == 1
        assert track.center_turn(.12) == 0.
    assert track.observe(None,1.46,sign*25.) == 0
    for t in [2.,2.04,2.08,2.12,2.16]:
        track.observe(arm,t,sign*19.5)
    assert track.center_turn(.12) == 0.


@pytest.mark.parametrize("mirror",[False,True])
def test_confirmed_fork_requires_new_measurements_and_exits_on_merged_pixels(mirror):
    image, raw, pairs, side = fork_image(mirror)
    chosen, _ = branch_path(raw,pairs,side,trace_bottom=True)
    ctl = MatDrive(PROFILE)
    ctl.context.alternatives,ctl.context.split_side = pairs,side
    ctl.context.fork_route = "red_approach"
    def step(i, image):
        t=1.+i*.05
        ctl.observation = dict(support="stripe")
        return ctl.steer_from_bottom(image,chosen,.4,t+.02,t,.05,True)[0]
    inner, outer = (1,0) if mirror else (0,1)
    phases=[]
    for i in range(20):
        pair=step(i,image)
        phases.append(ctl.choice["inner_reverse_phase"])
        if i<2:
            assert not ctl.observation["fork_confirmed"] and min(pair)>=0.
        if pair[inner]<0.:
            assert phases[-2]=="neutral" and ctl.observation["bottom_streak"]>=3
            assert pair[outer]==.4
            break
    else:
        pytest.fail("Verified near fork did not pass the signed command")
    merged = fork_image(mirror,merge=True)[0]
    pair = step(i+1,merged)
    assert min(pair)>=0. and ctl.choice["center_return_turn"]==0.
    assert ctl.observation["bottom_contact"] is None and not ctl.observation["fork_confirmed"]
    assert ctl.choice["control_y_px"]==211
    assert min(step(i+2,image))>=0. and ctl.observation["bottom_streak"]==1
    ctl.close()


def test_unknown_split_cannot_be_treated_as_a_confirmed_single_line():
    image, raw, pairs, side = fork_image()
    chosen,_ = branch_path(raw,pairs,side,trace_bottom=True)
    prob = (cv2.resize(image[:,:,0],(56,56))<152).astype(np.float32)
    ctl = MatDrive(PROFILE)
    ctl.frame_mask = np.stack((1.-prob,prob,prob))
    for i in range(24):
        t=1.+i*.05
        ctl.observation=dict(support="stripe")
        pair,_=ctl.steer_from_bottom(image,chosen,.4,t+.02,t,.05,True)
        assert ctl.observation["bottom_source"]=="fork_route_unknown"
        assert min(pair)>=0. and ctl.choice["center_return_turn"]==0.
    ctl.close()


def test_two_percent_entry_requires_an_actual_neutral_then_releases_on_half_pixel_return():
    gate=CornerReverse(.02,.5)
    for i in range(5):
        assert gate.inner_pwm(1.+i*.04,.98,90.,.4,.008001,True)==(.008001,"confirming")
    assert gate.inner_pwm(1.20,.98,90.,.4,.008,True)==(0.,"neutral")
    value,phase=gate.inner_pwm(1.24,.98,90.,.4,.008,True)
    assert -.18<=value<0. and phase=="reverse"
    assert gate.inner_pwm(1.28,.98,89.5,.4,.008,True)==(.008,"returning")
