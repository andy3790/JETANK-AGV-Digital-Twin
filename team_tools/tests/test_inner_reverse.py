from contextlib import nullcontext
from io import BytesIO, StringIO
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

TOOLS = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(TOOLS), str(TOOLS / "jetson_upload")]
from build_mat_drive import definitions
from mat_drive import CornerReverse, MatDrive, inner_reverse_limit, limit_drive_speed


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("speed", [.20, .40, 1.])
def test_signed_assist_has_a_neutral_frame_a_finite_pulse_and_a_forward_outer_track(sign, speed):
    reverse = CornerReverse()
    samples = [reverse.inner_pwm(i*.05, sign, sign*89., speed, 0., True) for i in range(28)]
    states = [s for _,s in samples]
    negative = [i for i,(value,_) in enumerate(samples) if value < 0.]
    assert len(negative) > 1
    assert states[negative[0]-1] == "neutral" and states[0] == "confirming"
    assert .12 <= (negative[0]-1)*.05 and (negative[-1]-negative[0]+1)*.05 <= .30
    assert min(value for value,_ in samples) == pytest.approx(-min(.18,.45*speed))
    assert all(0. < speed+value <= speed for value,_ in samples)
    assert states[-1] == "released" and samples[-1][0] == 0.


def test_saturation_and_fresh_geometry_are_required_and_an_inward_move_releases():
    reverse = CornerReverse()
    # A nearly stopped wheel which never reached zero retains its whole forward command.
    for i in range(16):
        value, _ = reverse.inner_pwm(i*.05, .97, 85., .4, .012, True)
        assert value == .012
    for i in range(16,22):
        value, state = reverse.inner_pwm(i*.05, 1., 85., .4, 0., False)
        assert value == 0. and state == "idle"
    samples = [reverse.inner_pwm(i*.05, 1., 85., .4, 0., True) for i in range(22,27)]
    assert samples[-1][0] < 0.
    assert reverse.inner_pwm(1.35, 1., 83., .4, 0., True) == (0., "returning")
    for i in range(28,50):
        assert reverse.inner_pwm(i*.05,1.,85.,.4,0.,True)[0] == 0.


def test_dispatch_caps_negative_pwm_against_the_latest_slider_and_forward_wheel():
    assert limit_drive_speed(.40,-.14,.10) == (.10,-.045)
    assert limit_drive_speed(-.14,.40,0.) == (0.,0.)
    assert limit_drive_speed(-.08,.40,.40) == (-.08,.40)
    assert limit_drive_speed(-.13,-.1,.3) == (0.,0.)
    for invalid in (float("nan"), float("inf"), -float("inf")):
        assert limit_drive_speed(invalid,.4,.4) == (0.,0.)
        assert limit_drive_speed(.4,invalid,.4) == (0.,0.)
        assert limit_drive_speed(-.14,.4,invalid) == (0.,0.)
    forward = .2857146
    cap = inner_reverse_limit(forward)
    assert inner_reverse_limit(float("%.6f" % forward)) == cap
    assert limit_drive_speed(forward,-1.,.40) == (forward,-cap)


@pytest.mark.parametrize("mirror", [False,True])
def test_full_controller_preserves_outer_speed_releases_on_recovery_and_holds_zero_on_loss(mirror):
    ctl = MatDrive({"steering_policy":"bottom_center", "inner_reverse_assist":True, "steady_bias_limit":.38})
    def step(i, x, blank=False):
        bgr=np.full((224,224,3),192,np.uint8)
        if not blank:
            pts=np.array([(x,223),(x+3,210),(x+15,186),(x+28,153),(x+45,96),(x+60,45)])
            if mirror:
                pts[:,0]=223-pts[:,0]
            cv2.polylines(bgr,[pts.astype(np.int32)],False,(35,35,35),14)
        ink=cv2.resize(bgr[:,:,0],(56,56))<130
        ctl.frame_mask=np.stack((~ink,ink,np.zeros_like(ink))).astype(np.float32)
        ctl.frame_turn=.9 if mirror else -.9
        t=2.+i*.05
        return ctl.step(bgr,.4,t+.025,t)[0]
    inside, outside = (0,1) if mirror else (1,0)
    for i in range(36):
        pair=step(i,205)
        if pair and pair[inside]<0.:
            break
    else:
        pytest.fail("A measured single stripe on the outside edge never triggered reverse")
    assert pair[outside]==.4 and pair[inside]>=-.18
    recovered=step(i+1,195)
    assert recovered[inside]==0. and recovered[outside]==.4
    assert step(i+2,195,True) is None and ctl.target is None
    assert step(i+3,205) is None and step(i+4,205) is None
    pair=step(i+5,205)
    assert pair and min(pair)>=0.
    ctl.close()


def _worker_fixture(lines, signed):
    # Exercise the same source extracted by the real ZIP builder. The clock,
    # poller and robot are memory fixtures, including expiry during silence.
    now = [1.]
    stream = BytesIO(b"".join(line+b"\n" for _,line in lines))
    arrivals = iter(when for when,_ in lines)
    ready = [next(arrivals,None)]
    calls, reports = [], []
    class Robot:
        def stop(self):
            calls.append(("stop",now[0]))
        def set_motors(self,left,right):
            calls.append(("set",now[0],left,right))
    class Poll:
        def register(self,*args): pass
        def poll(self,timeout):
            if timeout is not None:
                end=now[0]+timeout/1000.
                if ready[0] is None or ready[0]>end:
                    now[0]=end
                    return []
            if ready[0] is None:
                return [(0,16)]
            now[0]=ready[0]
            ready[0]=next(arrivals,None)
            return [(0,1)]
    scope=dict(motor_lock=lambda _:nullcontext(),time=SimpleNamespace(monotonic=lambda:now[0]),math=math,
               select=SimpleNamespace(poll=Poll,POLLIN=1,POLLHUP=16,POLLERR=8,POLLNVAL=32),
               MAX_AGE=.20,LEASE=.18,MAX_PWM=1.)
    exec(definitions(TOOLS/"jetson_upload"/"road_lab.py",["motor_worker"]),scope)
    def run():
        scope["motor_worker"](stream,"memory",robot_factory=Robot,status=StringIO(),
                              report=lambda *r:reports.append(r),reverse_limit=inner_reverse_limit if signed else None)
    return run,calls,reports


def test_worker_passes_both_signed_directions_and_keeps_expiry_and_stale_stops():
    rows=[(1.,b"1.0 -0.18 0.40 1"), (1.30,b"1.0 0.40 -0.18 2"),
          (1.35,b"1.35 0.40 -0.18 3"), (1.40,b"1.4 0 0 4")]
    run,calls,reports=_worker_fixture(rows,True)
    run()
    assert [c[2:] for c in calls if c[0]=="set"]==[(-.18,.40),(.40,-.18)]
    assert [r[1] for r in reports]==["startup","fresh_command","lease_expired","stale_capture","fresh_command","zero_command","worker_exit"]
    assert calls[-1][0]=="stop"


@pytest.mark.parametrize("signed,left,right", [(False,-.01,.4),(True,-.19,.40),(True,-.05,.10),
                           (True,-.01,-.01),(True,0.,-.01),(True,float("nan"),.4),(True,1.01,-.14)])
def test_worker_rejects_out_of_envelope_and_keeps_legacy_callers_forward_only(signed,left,right):
    line=("1.0 %s %s 1"%(left,right)).encode()
    run,calls,_=_worker_fixture([(1.,line)],signed)
    with pytest.raises(ValueError):run()
    assert [c[0] for c in calls]==["stop","stop"]
