from pathlib import Path
import sys
import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "jetson_upload"))
from mat_drive import MatDrive, bottom_contact


def scene(x, top=None):
    image = np.full((224, 224, 3), 188, np.uint8)
    cv2.line(image, (x, 223), (x if top is None else top, 45), (35, 35, 35), 13)
    line = cv2.resize(image[:, :, 0], (56, 56)) < 150
    return image, np.stack((~line, line, np.zeros_like(line))).astype(np.float32)


def test_bottom_is_measured_on_the_selected_branch_and_the_last_pixel_row():
    image = np.full((224, 224, 3), (142, 83, 88), np.uint8)
    # Purple ground and gray tape have almost the same luminance.
    cv2.line(image, (47, 198), (72, 223), (89, 88, 84), 13)
    cv2.line(image, (118, 198), (112, 223), (89, 88, 84), 15)
    path = [(65., 216), (55., 206), (45., 196)]
    span = bottom_contact(image, path)
    assert span and abs(sum(span)/2. - 72.) <= 3.
    image[219] = (142, 83, 88)
    assert bottom_contact(image, path) is None


def test_bottom_distinguishes_clipping_and_a_split_below_the_anchor():
    image, _ = scene(1)
    assert bottom_contact(image, [(1, 216), (1, 206)])[0] == 0
    image = np.full_like(image, 195)
    image[205:224, 52:71] = 45
    image[219:224, 60:63] = 195
    assert bottom_contact(image, [(61, 216), (61, 206)]) is None


@pytest.mark.parametrize("speed", [.4, 1.])
@pytest.mark.parametrize("predicted", [-1., 1.])
def test_bottom_turn_sign_is_immediate_at_both_speeds(speed, predicted):
    ctl = MatDrive({"steering_policy":"bottom_center", "track_probability":.6})
    for i, x in enumerate([75, 75, 75, 100, 126, 145, 151, 112]):
        image, ctl.frame_mask = scene(x)
        ctl.frame_turn = predicted
        t = 1. + .05*i
        pair, _ = ctl.step(image, speed, t+.02, t)
        if i < 2:
            assert pair is None
            continue
        contact = ctl.observation["bottom_contact"]
        assert contact and abs(contact["x"]-x) < 1.
        assert ctl.choice["target_x_px"] == 111.5 and max(pair) <= speed
        if x == 112:
            assert abs(pair[1]-pair[0]) < .01
        else:
            assert (111.5-x)*(pair[1]-pair[0]) > 0.
            offset = abs(111.5-x)/111.5
            assert abs((pair[1]-pair[0])/max(pair)) == pytest.approx(offset*(.60+.54*offset) + abs(ctl.choice["persistent_turn"]), abs=.015)


def test_unseen_bottom_is_not_reported_and_memory_cannot_move_on_blank():
    ctl = MatDrive({"steering_policy":"bottom_center"})
    image, ctl.frame_mask = scene(65)
    image[219:] = 188
    ctl.frame_turn = -.9
    for i in range(3):
        pair, _ = ctl.step(image, .4, 1.02+i*.05, 1.+i*.05)
    assert pair and ctl.choice["action"] == "visible_segment"
    assert ctl.observation["bottom_contact"] is None and ctl.choice["bottom_error_px"] is None
    assert ctl.choice["control_y_px"] == 216
    assert ctl.step(np.full_like(image, 188), .4, 1.17, 1.15)[0] is None
    assert ctl.count == 0 and ctl.target is None


def test_sustained_parallel_bias_is_bounded_and_drops_when_line_crosses():
    ctl = MatDrive({"steering_policy":"bottom_center"})
    for i in range(35):
        im, ctl.frame_mask = scene(66)
        ctl.frame_turn = -1.
        pair, _ = ctl.step(im, .4, 1.025+i*.05, 1.+i*.05)
        if i == 2:
            assert pair[1] > pair[0] and ctl.choice["persistent_turn"] == 0.
    assert .15 < ctl.choice["persistent_turn"] <= .25
    im, ctl.frame_mask = scene(126)
    pair, _ = ctl.step(im, .4, 2.775, 2.75)
    assert pair[0] > pair[1] and ctl.choice["persistent_turn"] == 0.
    ctl.stop("user")
    assert ctl.bottom_sample is None


@pytest.mark.parametrize("mirror", [False, True])
def test_a_visible_bend_turns_before_the_centered_bottom_moves(mirror):
    ctl = MatDrive({"steering_policy":"bottom_center"})
    image = np.full((224,224,3), 188, np.uint8)
    points = [(112,223),(112,186),(111,155),(107,135),(94,106),(67,76),(42,56)]
    if mirror:
        points = [(223-x,y) for x,y in points]
    cv2.polylines(image,[np.array(points,np.int32)],False,(30,30,30),13)
    mask = cv2.resize(image[:,:,0],(56,56)) < 150
    ctl.frame_mask = np.stack((~mask,mask,np.zeros_like(mask))).astype(np.float32)
    ctl.frame_turn = 1. if mirror else -1.
    for i in range(4):
        pair,_ = ctl.step(image,.4,1.025+i*.05,1.+i*.05)
    assert abs(ctl.choice["bottom_error_px"]) <= 2.
    assert abs(ctl.choice["curve_turn"]) > .12
    assert (pair[0] > pair[1]) == mirror
