import math
import numpy as np
import pytest
from jetank_ml.camera import project
from jetank_ml.calibration import fit_extrinsics


def test_extrinsic_fit_uses_body_origin_and_heldout_points():
    pitch=math.radians(45)
    transform=np.eye(4)
    transform[:3,:3]=[[0,-math.sin(pitch),math.cos(pitch)],[-1,0,0],[0,-math.cos(pitch),-math.sin(pitch)]]
    transform[:3,3]=[.2,0,.09]
    cam=dict(width=224,height=224,projection='opencv_fisheye',fx=100.,fy=133.,cx=112.,cy=112.,distortion=[0,0,0,0],intrinsics_status='measured',ground_z_m=.003)
    xy=np.array([[x,y] for x in [.28,.34,.40,.46] for y in [-.08,0,.08]])
    uv,valid,_=project(np.c_[xy,np.full(len(xy),.003)],cam,transform)
    assert valid.all()
    points=dict(measurement_status='measured',points=[dict(split='check' if i in (1,4,8,9) else 'fit',body_xy_m=p.tolist(),uv_px=u.tolist()) for i,(p,u) in enumerate(zip(xy,uv))])
    fit=fit_extrinsics(cam,points)
    assert fit['status']=='measured'
    np.testing.assert_allclose(fit['body_from_camera_opencv'],transform,atol=1e-8)
    points['points'][1]['uv_px'][0]+=20
    fit=fit_extrinsics(cam,points)
    assert fit['status']=='fit_failed_validation'


def test_estimated_intrinsics_cannot_be_promoted():
    with pytest.raises(ValueError,match='intrinsic'):
        fit_extrinsics({'status':'unmeasured'},{'measurement_status':'measured'})
