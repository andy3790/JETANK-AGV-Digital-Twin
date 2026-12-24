"""New regressions specific to image-only driving on the original mat."""
from pathlib import Path
import sys
import cv2
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"jetson_upload"))
from auto_track import AutoTrack
from image_follow import visible_path, edge_pigment


def frame(x, horizontal=False):
    bgr=np.full((224,224,3),190,np.uint8)
    ends=((x,152),(x+65,150)) if horizontal else ((x,223),(x-13,60))
    cv2.line(bgr,*ends,(22,22,22),9)
    ink=cv2.resize(bgr[:,:,0],(56,56))<120
    mask=np.stack((~ink,ink,np.zeros_like(ink))).astype(np.float32)
    return bgr,mask


@pytest.mark.parametrize("x,turn",[(22,.84),(209,-.84)])
def test_edge_turn_without_pose_or_heading(x,turn):
    bgr,mask=frame(x)
    ctl=AutoTrack(dict(control_space="image",track_probability=.6))
    ctl.frame_mask,ctl.frame_turn=mask,turn
    commands=[ctl.step(bgr,.39,t+.03,t)[0] for t in (1.,1.05,1.1)]
    assert commands[:2]==[None,None]
    left,right=commands[2]
    assert max(left,right)==pytest.approx(.39)
    assert (right-left)*turn>.12
    assert ctl.step(bgr,.39,1.4,1.14)[0] is None
    assert ctl.step(bgr,.39,1.48,1.45)[0] is None


def test_acute_merge_needs_current_pigment_and_prediction():
    bgr,mask=frame(22,horizontal=True)
    path,reason=visible_path(bgr,mask,[],.6)
    assert len(path)>=3 and reason=="edge_or_crosswise"
    assert not visible_path(np.full_like(bgr,155),mask,path,.6)[0]
    empty=mask.copy()
    empty[0],empty[1:]=1,0
    assert not visible_path(bgr,empty,path,.6)[0]


def test_short_side_border_needs_black_pigment_under_a_blue_cast():
    path=[(222.,206),(222.,196),(222.,186)]
    frame=np.full((224,224,3),155,np.uint8)
    frame[178:210,219:]=(82,54,58)
    assert not edge_pigment(frame,path)
    frame[178:210,219:]=(54,42,38)
    assert edge_pigment(frame,path)


def test_bright_tape_has_two_brighter_flanks_but_a_floor_seam_has_one():
    path = [(110., y) for y in range(216, 151, -8)]
    stripe = np.full((224, 224, 3), 185, np.uint8)
    stripe[:, 105:116] = 126
    assert edge_pigment(stripe, path)
    seam = np.full_like(stripe, 185)
    seam[:, 105:] = 126
    assert not edge_pigment(seam, path)


def test_small_corner_fragment_requires_contrast_and_matching_turn():
    image=np.full((224,224,3),178,np.uint8)
    contour=np.array([[0,214],[0,223],[5,223]],np.int32)
    cv2.fillPoly(image,[contour],(28,28,28))
    mask=np.zeros((3,56,56),np.float32)
    mask[0]=1.
    mask[0,54:,:2]=0.
    mask[1,54:,:2]=1.
    ctl=AutoTrack(dict(control_space="image",track_probability=.6))
    ctl.frame_mask=mask
    ctl.frame_turn=-.97
    assert all(ctl.step(image,.39,t+.025,t)[0] is None for t in (1.,1.05,1.1))
    ctl.frame_turn=.97
    moving=[ctl.step(image,.39,t+.025,t)[0] for t in (1.15,1.2,1.25)]
    assert moving[:2]==[None,None] and moving[-1][1]>moving[-1][0]
    flat=np.full_like(image,178)
    assert ctl.step(flat,.39,1.33,1.30)[0] is None


def test_immediate_loss_discards_previous_path_and_replacement_needs_three_new_frames():
    bgr,mask=frame(110)
    ctl=AutoTrack(dict(control_space="image",track_probability=.6))
    ctl.frame_mask,ctl.frame_turn=mask,.4
    images=[bgr]*3+[np.full_like(bgr,119)]+[bgr]*3
    commands=[ctl.step(im,.39,4.+i*.05+.03,4.+i*.05)[0] for i,im in enumerate(images)]
    assert list(map(bool,commands))==[False,False,True,False,False,False,True]
    ctl.frame_turn=np.nan
    assert ctl.step(bgr,.39,4.39,4.36)[0] is None
    assert ctl.cause=="invalid_turn"
