"""Recovery must follow the same measured rectangle stripe on either side."""
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pytest

TOOLS = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(TOOLS / "jetson_upload"), str(TOOLS)]
from mat_drive import MainlineRejoin, MatDrive, rejoin_contact_key
from rejoin_metrics import score


@pytest.mark.parametrize("side", [-1., 1.])
def test_holds_a_slow_return_and_releases_before_a_fast_crossing(side):
    law = MainlineRejoin(.90)
    def drive(i, magnitude, route="single", ordinary=.35, corner=.10):
        return law.steer(route, 1. + i*.05, side*magnitude, .05, .06,
                         -side*.10, 0., side*ordinary, side*corner)
    for i in range(26):
        turn, phase, _ = drive(i, 52.)
    assert side*turn > .80 and law.trim == pytest.approx(.25)
    for i, mag in enumerate([51.,50.,49.,48.],26):
        turn, phase, _ = drive(i,mag)
        assert phase == "rejoining" and side*turn > .72
    for i, mag in enumerate([41.,34.,27.,20.],30):
        turn, phase, ahead = drive(i,mag)
    assert phase == "approaching_center" and ahead < 12. and side*turn < .35
    turn, phase, _ = drive(34,9.,ordinary=.52,corner=.52)
    assert phase=="following" and turn == side*.52 and law.trim == 0.


def test_route_change_lost_bottom_clock_gap_and_jump_discard_effort():
    law = MainlineRejoin(.9)
    def step(t, error, key):
        return law.steer(key,t,error,.05,.05,0.,0.,.3,0.)
    for i in range(20):
        step(1.+i*.05,55.,("red_approach",0))
    assert law.trim > .2
    assert step(2.,55.,("red_approach",1))[0] == .3 and not law.trim
    for t in [2.05,2.10,2.15,2.20]:
        step(t,55.,("red_approach",1))
    assert law.trim > 0.
    assert step(2.25,55.,None)[1] == "no_verified_bottom" and not law.trim
    step(3.,55.,"single")
    assert step(3.30,55.,"single")[1] == "acquiring"
    assert step(3.35,25.,"single")[1] == "acquiring"
    assert step(3.35,25.,"single")[1] == "acquiring"
    ctl = MatDrive({"mainline_rejoin_gain":.9})
    ctl.rejoin = law
    ctl.stop("user_stop")
    assert not ctl.rejoin.history.samples and not ctl.rejoin.side


def test_distant_fork_or_locked_stem_needs_support_through_its_foreground():
    path = [(60.,y) for y in range(216,125,-5)]
    strength = np.zeros((224,224),np.uint8)
    strength[:,55:66] = 25
    ctx = SimpleNamespace(fork_route="yellow_exit",split_side=1,alternatives=[(146,15,60)])
    def key(state="distant_fork",span=(50,70)):
        return rejoin_contact_key(ctx,state,None,span,path,strength)
    assert key()==("stem","yellow_exit",1) and key("yellow_crossing")=="locked_rectangle"
    assert key("fork_bottom_unresolved") is None and key("fork_route_unknown") is None
    assert key(span=(0,20)) is None
    strength[196,60]=0
    assert key() is None
    strength[196,60]=25
    ctx.alternatives=[(201,20,60)]
    assert key() is None
    ctx.alternatives=[(146,15,60)]
    ctx.split_side=None
    assert key() is None


def test_field_score_separates_recovery_crossing_missing_bottom_and_speed_change():
    errors = [44,45,18,15,10,8,9,8, 50,-21,None, 44,42,41]
    def frame(i,e):
        contact = {"x":111.5-e} if e is not None else None
        return dict(frame=i, capture_mono_s=i*.05, slider_pwm=.4 if i<13 else 1.,
                    command_pwm=[.1,.4], track_observation={"bottom_contact":contact})
    result=score(frame(i,e) for i,e in enumerate(errors))
    low=result[.4]
    assert low["confirmed"]==1 and low["interrupted"]==2
    assert low["median_stable_entry_s"]==.10 and low["crossed_opposite_20"]==1
    assert low["outside_40_s"]==pytest.approx(.20)
    assert result[1.]["observed_s"]==0. and result[1.]["interrupted"]==1


def test_replay_dispatch_cap_requires_both_the_next_slider_and_measured_command():
    from mat_drive import limit_drive_speed
    from replay_inner_reverse import dispatch_slider_changes
    frame = dict(frame=5, slider_pwm=.4, policy_pwm=[.104,.4], command_pwm=[.104,.39])
    following = dict(frame=6, slider_pwm=.39)
    assert dispatch_slider_changes([frame,following],limit_drive_speed) == {5:.39}
    assert not dispatch_slider_changes([dict(frame,command_pwm=[.08,.39]),following],limit_drive_speed)
    assert not dispatch_slider_changes([frame,dict(following,frame=8)],limit_drive_speed)
