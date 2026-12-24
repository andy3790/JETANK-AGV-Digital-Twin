from pathlib import Path
import sys
import cv2
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"jetson_upload"))
from mat_context import MatContext, ROWS, YellowCrossing
from mat_drive import MatDrive, row_x


def crossing_image(outer=38, draw_outer=True):
    # The second arm crosses from the right below the X to the left above it.
    image = np.full((224,224,3),192,np.uint8)
    image[64:110, max(0,outer-39):outer+42] = (28,180,183)
    branch = np.zeros((224,224),np.uint8)
    main = np.zeros_like(branch)
    cv2.line(branch,(outer+89,223),(outer-26,51),255,13)
    if draw_outer:
        cv2.line(main,(outer,223),(outer,36),255,11)
    image[(branch|main)>0] = (42,43,46)
    shrink = lambda x: cv2.resize(x,(56,56)).astype(np.float32)/255.
    primary,secondary = shrink(main),shrink(branch)
    return image,np.stack((1.-np.maximum(primary,secondary),primary,secondary))


@pytest.mark.parametrize("x",[34,115])
def test_rectangle_stays_on_current_ink_across_a_change_of_branch_order(x):
    lock = YellowCrossing()
    lock.remember([(int(y),float(x),x+42.) for y in ROWS if y>=146],1.)
    image,mask = crossing_image(x)
    path = lock.follow(image,mask,"yellow","yellow",1.05)
    # The S is to the right at row 186, to the left at row 66.
    assert abs(row_x(path,186)-x)<3. and abs(row_x(path,66)-x)<3.
    assert lock.accepts_bottom((x-5,x+5),216)
    assert not lock.accepts_bottom((x+60,x+84),216)
    assert not lock.accepts_bottom((x-5,x+5),171)


def test_missing_or_stale_arm_cannot_start_a_crossing_from_memory():
    context=MatContext({"junction_policy":"yellow_through"})
    ctx=context.crossing
    ctx.remember([(int(y),42.,110.) for y in ROWS if y>=146],1.)
    im,mask=crossing_image(42)
    assert ctx.follow(im,mask,"yellow","yellow",1.25) is None
    ctx.remember([(int(y),42.,110.) for y in ROWS if y>=146],2.)
    assert ctx.follow(im,mask,"yellow","yellow",2.05)
    blank=np.full_like(im,192)
    far=np.zeros_like(mask)
    far[1,:,38:43]=1.
    cv2.line(blank,(166,223),(166,35),(40,40,40),13)
    for t in (2.10,2.19,2.30,2.40):
        assert ctx.follow(blank,far,"yellow","yellow",t)==[]
    assert ctx.follow(im,mask,"yellow","yellow",2.45)
    assert ctx.follow(im,mask,None,None,2.70) is None


def test_active_junction_checks_the_ink_even_on_a_crosswise_model_tip():
    ctx=MatContext({"junction_policy":"yellow_through"})
    im,mask=crossing_image()
    ctx.crossing.remember([(int(y),38.,115.) for y in ROWS if y>=146],1.)
    assert ctx.crossing.follow(im,mask,"yellow","yellow",1.05)
    competing=[(110.,216),(90.,181),(60.,131)]
    chosen=ctx.observe(im,mask,competing,1.11,False,("yellow",0.))
    assert ctx.direction=="yellow_through" and abs(row_x(chosen,186)-38.)<3.


def test_persistent_offset_adds_inner_track_correction_only_for_recent_measured_ink():
    def commands(limit, offsets=(0, 0, 0, 0)):
        ctl=MatDrive({"steering_policy":"bottom_center","steady_bias_limit":limit})
        output=[]
        for i,x in enumerate([66]*44 + [78,89,101,113]):
            im=np.full((224,224,3),194,np.uint8)
            pts=np.array(list(zip([x]+[x+d for d in offsets],[223,195,161,111,60])),np.int32)
            cv2.polylines(im,[pts],False,(35,35,35),13)
            mask=cv2.resize(im[:,:,0],(56,56))<150
            ctl.frame_mask=np.stack((~mask,mask,np.zeros_like(mask))).astype(np.float32)
            ctl.frame_turn=-.9
            t=1.+i*.05
            pair,_=ctl.step(im,.4,t+.025,t)
            output.append((pair, (ctl.choice or {}).get("measured_persistence",0.)))
        ctl.stop("user")
        assert not ctl.center_window and ctl.target is None
        return output
    old,new=commands(0.),commands(.38)
    assert new[42][1]>.9 and new[42][0][0]<old[42][0][0]-.025
    assert new[42][0][1]==old[42][0][1]==.4
    assert new[44][1]==0. and new[-1][1]==0.
    bend=commands(.38,(1,12,22,39))
    assert 0. < bend[42][1] < new[42][1]


def test_visible_competitor_holds_zero_and_measured_rectangle_needs_three_new_frames():
    ctl=MatDrive({"steering_policy":"bottom_center","junction_policy":"yellow_through"})
    im,mask=crossing_image(40)
    ctx=ctl.context.crossing
    ctx.remember([(int(y),40.,110.) for y in ROWS if y>=146],1.)
    assert ctx.follow(im,mask,"yellow","yellow",1.05)
    competitor=np.full_like(im,192)
    cv2.line(competitor,(165,223),(165,36),(36,36,36),15)
    line=cv2.resize(competitor[:,:,0],(56,56))<150
    ctl.frame_mask=np.stack((~line,line,np.zeros_like(line))).astype(np.float32)
    ctl.frame_turn=.3
    for i in range(7):
        t=1.10+i*.05
        pair,_=ctl.step(competitor,.4,t+.025,t,frame_marker=("yellow",0.))
        assert pair is None and ctl.cause=="outer_not_visible" and ctl.target is None
    ctl.frame_mask=mask
    for i in range(3):
        t=1.45+i*.05
        pair,_=ctl.step(im,.4,t+.025,t,frame_marker=("yellow",0.))
        assert bool(pair)==(i==2)
    assert ctl.context.direction=="yellow_through"


def test_reanchor_on_a_visible_merged_crossing_requires_same_near_arm():
    lock = YellowCrossing()
    im, mask = crossing_image(70)
    lock.guide = np.array([45.,25.,0.])
    lock.rows = ROWS >= 166
    trace = [(70.,int(y)) for y in ROWS[::2]]
    path,_ = lock.reacquire_from_trace(im,mask,trace)
    assert path and abs(row_x(path,186)-70.)<3. and abs(row_x(path,86)-70.)<3.
    shifted = [(x+65.,y) for x,y in trace]
    assert not lock.reacquire_from_trace(im,mask,shifted)[0]
    empty = np.full_like(im,192)
    assert not lock.reacquire_from_trace(empty,np.zeros_like(mask),trace)[0]
    lock.rows = ROWS <= 151
    assert not lock.reacquire_from_trace(im,mask,trace)[0]
