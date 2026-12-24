from pathlib import Path
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"jetson_upload"))
from mat_context import MatContext, boundary_only
from mat_drive import MatDrive


def observation(color=None):
    frame=np.full((224,224,3),200,np.uint8)
    if color:
        cv2.rectangle(frame,(120,20),(220,120),color,-1)
    cv2.line(frame,(70,223),(70,35),(20,20,20),9)
    cv2.line(frame,(95,223),(95,35),(22,22,22),9)
    mask=np.ones((3,56,56),np.float32)
    path=[(95,y) for y in range(216,35,-10)]
    return frame,mask,path


def test_direction_needs_order_and_fresh_fork_evidence():
    ctl=MatContext(dict(marker_seconds=1.5))
    red,mask,path=observation((20,30,200))
    empty,_,_=observation()
    for i in range(3):
        ctl.observe(red,mask,path,.05*i,True)
    selected=ctl.observe(empty,mask,path,.20,True)
    assert ctl.direction=='red_approach' and ctl.alternatives
    assert selected[0][0]==pytest.approx(70,abs=2)
    # There is no stored image to steer on across a gap or after a stop.
    ctl.reset()
    assert not ctl.history and not ctl.branches
    assert ctl.observe(empty,mask,path,2.,True)==path
    for t in (3.,3.05,3.10):ctl.observe(red,mask,path,t,True)
    yellow,_,_=observation((0,210,230))
    for t in (3.2,3.25,3.3):ctl.observe(yellow,mask,path,t,True)
    assert ctl.travel_direction=='red_to_yellow'
    ctl.observe(empty,mask,path,5.2,True)
    assert ctl.landmark is None and ctl.travel_direction=='unknown'


def test_same_frame_only_ablation_forgets_previous_marker():
    ctl=MatContext(dict(context_mode='current'))
    red,mask,path=observation((20,30,200))
    blank,_,_=observation()
    for t in (1.,1.05,1.10):ctl.observe(red,mask,path,t,True)
    assert ctl.observe(blank,mask,path,1.15,True)==path
    assert not ctl.branches


def test_loss_and_gaps_require_three_new_observations():
    ctl=MatDrive({})
    ink=np.full((224,224,3),200,np.uint8)
    cv2.line(ink,(112,223),(112,35),(18,18,18),12)
    black=cv2.resize(ink[:,:,0],(56,56))<120
    ctl.frame_mask=np.stack((~black,black,np.zeros_like(black))).astype(np.float32)
    ctl.frame_turn=0.
    def step(t,picture=ink):
        return ctl.step(picture,.40,t+.02,t)[0]
    assert [bool(step(t)) for t in (1.,1.05,1.1)]==[False,False,True]
    assert step(1.15,np.full_like(ink,170)) is None and not ctl.context.history
    assert [bool(step(t)) for t in (1.2,1.25,1.3)]==[False,False,True]
    assert [bool(step(t)) for t in (1.55,1.60,1.65)]==[False,False,True]
    ctl.stop('user_stop')
    assert not ctl.context.history and not ctl.path and not ctl.raw_path


def test_edge_motion_uses_capture_time_and_removes_old_geometry():
    ctx=MatContext({})
    for i in range(12):
        ctx.update(i*.05,i*.025,.2,100,96,70,True)
    assert ctx.edge_velocity==pytest.approx(.5)
    ctx.update(1.,0.,0.,112,112,112,False)
    assert ctx.edge_velocity==0. and len(ctx.history)==1


def test_clipped_dark_stripe_is_not_a_carpet_boundary():
    image=np.full((224,224,3),190,np.uint8)
    cv2.line(image,(0,201),(16,151),(15,15,15),9)
    path=[(0,201),(4,191),(7,181),(11,171),(14,161),(16,151)]
    assert not boundary_only(image,path)


def test_heading_can_span_a_longer_gap_than_a_fork_hint():
    ctl=MatContext(dict(marker_seconds=1.5,direction_seconds=3.))
    red,mask,path=observation((20,30,200))
    blank,_,_=observation()
    yellow,_,_=observation((0,210,230))
    for t in (1.,1.05,1.10):ctl.observe(red,mask,path,t,True)
    ctl.observe(blank,mask,path,2.7,True)
    assert ctl.landmark is None and ctl.direction=='unknown'
    for t in (3.6,3.65,3.7):ctl.observe(yellow,mask,path,t,True)
    assert ctl.travel_direction=='red_to_yellow'
    ctl.reset()
    assert ctl.travel_direction=='unknown'


def test_nearby_parallel_ink_keeps_its_two_bright_shoulders():
    rng=np.random.RandomState(82)
    image=np.full((224,224,3),205,np.uint8)
    p=[(x,y) for x,y in zip(range(35,17,-2),range(215,125,-10))]
    cv2.polylines(image,[np.array(p,np.int32)],False,(88,88,88),7)
    # The second stripe lies beyond a visible bright gap.
    for x,y in p:
        tex=rng.randint(60,120,(5,5,1)).astype(np.uint8)
        image[y-2:y+3,x+14:x+19]=tex
    assert not boundary_only(image,p)

def test_background_marker_belongs_to_the_same_frame():
    from mat_context import marker
    ctl = MatDrive({})
    red, _, _ = observation((0, 0, 210))
    orange, _, _ = observation((0, 100, 235))
    try:
        first = ctl.start_ink(red, context=True)
        second = ctl.start_ink(orange, context=True)
        for frame, task in ((red, first), (orange, second)):
            stripe, ink_ms, (observed, marker_ms) = task.result()
            assert stripe.shape == frame.shape[:2]
            assert observed == marker(frame)
            assert ink_ms >= 0. and marker_ms >= 0.
    finally:
        ctl.close()


@pytest.fixture
def native_camera(monkeypatch):
    import os
    import mat_context as context
    binary = os.environ.get('JETANK_TEST_FEATURE_LIBRARY')
    if binary:
        monkeypatch.setattr(context, '__file__', str(Path(binary).resolve().with_name('mat_context.py')))
    native = context.load_features()
    if native is None:
        pytest.skip('Native camera library is unavailable on this host')
    monkeypatch.setattr(context, 'FEATURES', native)
    return context, native


def test_compiled_camera_features_match_reference(monkeypatch, native_camera):
    context, compiled = native_camera
    rng = np.random.RandomState(2481)
    path = [(112, y) for y in range(216, 35, -10)]
    for i in range(96):
        frame = np.full((224, 224, 3), rng.randint(105, 245), np.uint8)
        first = int(rng.choice([0, 22, 75, 94, 106, 195, 219]))
        for x in (first, 112, first + 37):
            cv2.line(frame, (x, 223), (x+int(rng.randint(-12, 13)), 30),
                     (31, 33, 36), int(rng.randint(2, 20)))
        cv2.rectangle(frame, (10, 10), (85, 100), tuple(map(int,rng.randint(0, 256, 3))), -1)
        mask = rng.uniform(0., 1., (3, 56, 56)).astype(np.float32)
        monkeypatch.setattr(context, 'FEATURES', None)
        expected = context.marker(frame), context.fork_rows(frame, mask, path)
        monkeypatch.setattr(context, 'FEATURES', compiled)
        assert (context.marker(frame), context.fork_rows(frame, mask, path)) == expected

def test_native_trace_keeps_path_and_tie_order(native_camera):
    from auto_track import trace_stripe
    context, _ = native_camera
    assert context.trace_camera_rows(np.zeros((224,224),np.bool_),np.zeros((1,1),np.float32),np.empty((0,2))) is None
    rng = np.random.RandomState(418)
    for i in range(72):
        bgr = np.full((224,224,3), 215, np.uint8)
        strength = np.zeros(bgr.shape[:2], np.uint8)
        for x in rng.choice(218, size=6, replace=False):
            cv2.line(strength, (int(x),223), (int(x)+int(rng.randint(-30,31)),36),
                     int(rng.randint(15,180)), int(rng.randint(2,16)))
        if i % 6 == 0:
            strength.fill(0)
            for x in (62,162):
                cv2.line(strength,(x,223),(x,36),150,9)
        prob = None if i%2 else rng.uniform(.2,.99,(3,56,56)).astype(np.float32)
        previous = [(62.,186),(62.,126)] if i%3 else []
        data = bgr, prob, previous, .48, strength
        assert trace_stripe(*data, row_solver=context.trace_camera_rows) == trace_stripe(*data)

def test_raw_bgr_marker_quantization(monkeypatch, native_camera):
    context, native = native_camera
    rng = np.random.RandomState(72)
    for hue in (0, 8, 9, 19, 20, 38, 39, 40, 88, 89, 103, 104, 140, 141, 173, 174, 179):
        for saturation in (72, 74, 76, 180):
            for count in (28, 29, 60):
                thumb = np.full((784,3),(0,0,130),np.uint8)
                chosen = rng.choice(784,size=count,replace=False)
                thumb[chosen]=(hue,saturation,int(rng.choice([75,76,78,190])))
                color = cv2.cvtColor(thumb.reshape(28,28,3),cv2.COLOR_HSV2BGR)
                full = color.repeat(8,0).repeat(8,1)
                # Half-integer blue means exercise ties-to-even at palette boundaries.
                full[::2,:,0] += (full[::2,:,0]<255).astype(np.uint8)
                monkeypatch.setattr(context,'FEATURES',None)
                expected = context.marker(full)
                monkeypatch.setattr(context,'FEATURES',native)
                assert context.marker(full) == expected
