"""Regressions for physical measurement, freshness, route identity and simulator timing."""
import math
from pathlib import Path
import sys
import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "team_tools"), str(ROOT / "virtual_track"), str(ROOT / "team_tools/jetson_upload")]
from auto_track import AutoTrack, MeasureControl, trace_stripe, PULSES
from calibrate_field import fit_drive, measured_metrics, replay, drive_values
from field_twin import MatCamera, initial_profile, approved, sensor_rows
from field_phone import phone_poses, plane_transform
from field_timing import CommandTiming
from field_trials import trajectory, common_error, stopping_distance
from field_dataset import generate
from field_recordings import save


def stripe(x=110):
    image = np.full((224, 224, 3), 209, np.uint8)
    cv2.line(image, (x, 223), (x - 12, 42), (33, 33, 33), 9)
    mask = np.zeros((3, 56, 56), np.float32)
    mask[0] = 1.
    ink = cv2.resize(image[:, :, 0], (56, 56)) < 120
    mask[0, ink] = .01
    mask[1, ink] = .99
    return image, mask


def test_three_distinct_fresh_frames_and_immediate_stop():
    ctl = AutoTrack(initial_profile())
    im, mask = stripe(216)
    ctl.frame_mask = mask

    def use(i, frame=im):
        t = 20 + i * .05
        return ctl.step(frame, .39, t + .025, t)[0]
    assert [use(i) is not None for i in range(3)] == [False, False, True]
    assert not use(2) and ctl.cause == "invalid_or_stale"
    assert [use(i) is not None for i in (3, 4, 5)] == [False, False, True]
    assert not use(6, np.full_like(im, 177)) and ctl.cause == "track_lost"
    assert [use(i) is not None for i in (7, 8, 9)] == [False, False, True]
    assert not use(15) and ctl.count == 1
    ctl.stop("user_stop")
    assert not ctl.path and ctl.target is None


def test_fork_selects_outer_in_either_image_orientation():
    image, mask = stripe(82)
    cv2.line(image, (83, 221), (166, 43), (27, 27, 27), 8)
    lower = cv2.resize(image[:, :, 0], (56, 56)) < 120
    mask[2] = lower * (mask[1] < .5)
    for flip in (False, True):
        bgr = image[:, ::-1].copy() if flip else image
        probs = mask[:, :, ::-1].copy() if flip else mask
        path = trace_stripe(bgr, probs)
        assert path and abs(path[-1][0] - (153 if flip else 70)) < 9


def test_negatives_even_with_high_confidence_on_blank():
    ctl = AutoTrack(initial_profile())
    im, mask = stripe()
    for i in range(10):
        flat = np.full_like(im, 20 + i * 19)
        if i % 2:
            flat[:90] //= 2
        ctl.frame_mask = mask
        for j in range(4):
            t = 10 + i + j * .04
            assert ctl.step(flat, .39, t + .03, t)[0] is None


def test_missing_model_does_not_arm_from_optics_alone():
    frame, _ = stripe()
    controller = AutoTrack(initial_profile())
    for t in (10, 10.05, 10.10):
        assert controller.step(frame, .39, t + .03, t)[0] is None
    assert controller.cause == "missing_model_observation"


def test_corner_preview_uses_measured_delay_while_tracking():
    frame, mask = stripe()
    controller = AutoTrack(initial_profile())
    controller.frame_mask = mask
    for i in range(8):
        now = 11. + .05*i
        command,_ = controller.step(frame, .39, now+.08, now)
    assert command and controller.choice["delay_compensation_m"] > 0.
    assert controller.choice["visible_preview_m"] >= .06


def test_stopping_distance_ends_before_operator_repositioning():
    times = np.arange(0, 1.5, .02)
    positions = np.zeros((len(times), 3))
    positions[:, 0] = np.minimum(times * .10, .02)
    positions[times >= .7, 0] += .35
    distance = stopping_distance(times, positions, 0, 1.4)
    assert .016 <= distance <= .0201
    assert stopping_distance(times, positions, 0, .1) is None


def test_manual_and_delayed_motor_watchdog():
    m = MeasureControl()
    assert m.pulse("straight", (.39, .39), .5, 1.)
    assert not m.pulse("left", (.2, .39), .5, 1.2)
    assert m.step(None, .39, 1.30, 1.28)[0] == (.39, .39)
    assert m.step(None, .39, 1.5, 1.48)[0] is None
    c = CommandTiming()
    c.submit(0, .06, (.3, .3))
    assert c.advance(.04) == [(.04, (0., 0.))]
    result = c.advance(.5)
    assert sum(t for t, pair in result if any(pair)) == pytest.approx(.14)
    c.submit(.5, .25, (.3, .3))
    assert all(not any(p) for _, p in c.advance(.9))


def sample_segments(drive):
    result = []
    for name, (left, right, duration) in list(PULSES.items()) + [("onset", (p, p, .65)) for p in (.10, .18, .27)]:
        t = np.unique(np.r_[np.arange(0, 1.72, .04), .14 + duration])
        seg = dict(kind=name, times=t, poses=np.zeros((len(t), 3)), commands=[(.14, left, right), (.14 + duration, 0., 0.)], stop=.14 + duration)
        seg["poses"] = replay(seg, drive)
        result.append(seg)
    return result


def test_fit_independent_effective_drive_and_coast():
    actual = drive_values([.14, .17, .39, .45, .166, .087, .14])
    data = sample_segments(actual)
    fit = fit_drive(data)
    # Held-out amplitudes differ from the fitting pulses.
    test = sample_segments(actual)
    for s in test:
        t, left, right = s["commands"][0]
        s["commands"][0] = (t, left * .90, right * .95)
        s["poses"] = replay(s, actual)
    metrics = measured_metrics(test, fit)
    assert max(r["coast_error_m"] for r in metrics) < .0008
    assert all(r["yaw_rel"] < .02 for r in metrics if r["kind"].startswith("sharp"))
    assert abs(fit["left_deadband"] - .14) < .005 and abs(fit["right_deadband"] - .17) < .005


def test_phone_decode_tracking_and_shared_sync(tmp_path):
    path = tmp_path / "phone.avi"
    v = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25, (400, 300))
    assert v.isOpened()
    for i in range(51):
        fr = np.full((300, 400, 3), 175, np.uint8)
        for off, color in ((12, (50, 30, 230)), (-12, (50, 230, 30))):
            cv2.circle(fr, (171 + i + off, 150), 5, color, -1)
        v.write(fr)
    v.release()
    meta = dict(mat_side_m=.8, phone_height_m=1., marker_height_m=0., phone_foot_xy_m=[0, 0], marker_spacing_m=.08)
    run = dict(sync=[[0, 1], [2, 51]], video=path.name, corners_px=[[80, 30], [320, 30], [320, 270], [80, 270]], stickers_px=[[183, 150], [159, 150]])
    times, pose = phone_poses(run, meta, tmp_path, {1: {"capture_mono_s": 20.}, 51: {"capture_mono_s": 22.}})
    assert len(times) >= 50 and abs(pose[-1, 0] - pose[0, 0] - .1667) < .005
    assert max(abs(pose[:, 2])) < .1


def test_mat_projection_and_lap_scoring():
    p = initial_profile()
    import os
    requested = os.getenv("JETANK_TEST_DATA")
    textures = (Path(requested) if requested else ROOT) / "virtual_track/assets"
    if not requested and not (textures / "mat_albedo.png").is_file():
        pytest.skip("external mat photos required, set JETANK_TEST_DATA")
    twin = MatCamera(p, texture_dir=textures)
    road = np.asarray(twin.layout["outer_points"])
    i = 25
    xy = road[i]
    d = road[i + 1] - road[i]
    pose = (*xy, math.atan2(d[1], d[0]))
    rgb, label = twin.render(pose)
    assert rgb.shape == (224, 224, 3) and np.max(label) > 0
    pred = sensor_rows(p["camera"], pose, road, [180.5, 120.5, 80.5])
    matched = 0
    for y, xs in zip([180, 120, 80], pred):
        for x in xs:
            if 3 <= x < 221 and np.any(label[y, int(x) - 3:int(x) + 4] == 1):
                matched += 1
    assert matched >= 1
    path = np.vstack([road, road[:3]])
    points = [[i * .05, *p, 0.] for i, p in enumerate(path)]
    full = trajectory(twin.layout, points, 1)
    half = trajectory(twin.layout, points[:len(points) // 2], 1)
    assert full["lap"] and not half["lap"] and full["coverage"] > .99
    assert common_error(full["bins"], half["bins"])["shared_bins"] > 30


def test_unmeasured_profile_cannot_generate_candidate_data(tmp_path):
    prior = initial_profile()
    save(tmp_path / "prior.json", prior)
    assert not approved(prior)
    with pytest.raises(ValueError, match="physical calibration"):
        generate(tmp_path / "prior.json", tmp_path / "absent.json", tmp_path / "output")
    assert not (tmp_path / "output").exists()
