import ast
from pathlib import Path
import math
import numpy as np
import pytest

from jetank_ml.common import digest, ROOT
from jetank_ml.camera import rays, project, pixels_to_ground, visible
from jetank_ml.paths import samples, curvatures, world_to_body
from jetank_ml.controller import choose


def measured(spec):
    return dict(status='measured',camera_calibration_status='measured',thresholds_validated=True,contract_hash=digest(spec),model_hash='test',
                measured_latency_p99_s=.08,actuator_response_s=.02,max_frame_age_s=.2,max_speed_mps=.2,curve_speed_mps=.1,recovery_speed_mps=.05,
                effective_track_spacing_m=.2,trusted_horizon_m=.3,distance_margin_m=.04,recovery_lateral_m=.06,
                braking_table=[[0,0],[.05,.01],[.1,.03],[.2,.10]],left_speed_pwm=[[0,0],[.1,.4],[.3,1]],right_speed_pwm=[[0,0],[.1,.4],[.3,1]])


def output(y=0):
    return (np.array([[[12.,-12.,-12.]]*3]),np.array([[[.18,y],[.27,y],[.36,y]]]),np.full((1,3),12.),np.full((1,1),12.))


def test_arc_and_body_axes(spec):
    left=samples(spec,0); right=samples(spec,2)
    np.testing.assert_allclose(left[:,:1],right[:,:1])
    np.testing.assert_allclose(left[:,1:],-right[:,1:])
    assert left[-1,2] == pytest.approx(math.pi/3)
    points=world_to_body([[1,3,0]],dict(x=1,y=2,yaw=math.pi/2))
    np.testing.assert_allclose(points,[[1,0]],atol=1e-9)


def test_camera_projection_roundtrip():
    cam=dict(fx=100.,fy=133.,cx=112.,cy=112.,width=224,height=224,distortion=[.01,-.002,0,0])
    uv=np.array([[20.5,40.5],[112.5,112.5],[180.5,200.5]])
    points=rays(uv,cam)*.5
    got,valid,_=project(points,cam,np.eye(4))
    assert valid.all()
    np.testing.assert_allclose(got,uv,atol=1e-6)
    cam['body_from_camera_opencv']=[[0,0,1,.2],[-1,0,0,0],[0,-1,0,.1],[0,0,0,1]]
    ground=pixels_to_ground([[112,180]],cam)
    assert ground[0,0]>.2 and ground[0,1]==pytest.approx(0)
    with pytest.raises(ValueError): pixels_to_ground([[112,40]],cam)


def test_occluded_ground_is_not_visible():
    cam=dict(fx=100.,fy=100.,cx=112.,cy=112.,width=224,height=224,distortion=[0]*4)
    depth=np.full((224,224),.2); sem=np.ones((224,224),np.uint8)
    mask,_=visible([[0,0,.4]],cam,np.eye(4),depth,sem,[1])
    assert not mask[0]


def test_controller_not_unconditional_left(spec):
    c=measured(spec)
    assert choose(output(),spec,c,.05,'test')['action']=='straight'
    result=choose(output(-.12),spec,c,.05,'test')
    assert result['action']=='right'
    assert result['curvature_per_m']==curvatures(spec)[2]
    assert result['yaw_rate_rps']==pytest.approx(result['speed_mps']*curvatures(spec)[2])
    assert result['speed_mps']<=c['recovery_speed_mps']
    assert result['left_pwm']>result['right_pwm']
    assert result['stopping_budget_m']<=result['trusted_horizon_m']


def test_controller_unknown_hidden_stale_unmeasured(spec):
    c=measured(spec)
    out=list(output())
    out[0][:]=[-12,-12,12]
    assert choose(out,spec,c,.05)['reason']=='no_observable_clear_candidate'
    out=list(output());out[3][:]=-12
    assert choose(out,spec,c,.05)['reason']=='road_not_visible_search_required'
    assert choose(output(),spec,c,1)['reason']=='stale_frame'
    c['status']='unmeasured'
    assert choose(output(),spec,c,.05)['speed_mps']==0


def test_no_arbitrary_turn_when_chosen_path_blocked(spec):
    out=list(output(-.12));out[0][0,2]=[-12,12,-12]
    r=choose(out,spec,measured(spec),.05)
    assert r['action'] in ('left','straight')
    assert r['curvature_per_m'] in curvatures(spec)[:2]


def test_no_speed_extrapolation(spec):
    c=measured(spec);c['distance_margin_m']=.299
    assert choose(output(),spec,c,.05)['speed_mps']==0


def test_nano_files_parse_with_python36():
    for name in ('common','preprocess','paths','controller','nano','live'):
        ast.parse((ROOT/'jetank_ml'/(name+'.py')).read_text(encoding='utf-8'),feature_version=(3,6))
    ast.parse((ROOT/'toolkit.py').read_text(encoding='utf-8'),feature_version=(3,6))
