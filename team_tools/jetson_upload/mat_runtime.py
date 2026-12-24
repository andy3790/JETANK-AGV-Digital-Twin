"""Shared road inference, timing and records for live driving and motor-isolated playback."""
import gc
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
import cv2
import numpy as np
from drive_hardware import MaskRunner, _build_core


def digest(path):
    with Path(path).open("rb") as f:
        h=hashlib.sha256()
        for block in iter(lambda:f.read(262144), b""):
            h.update(block)
    return h.hexdigest()


def prepare(folder):
    import fcntl
    folder=Path(folder)
    config=json.loads((folder/"drive.json").read_text(encoding="utf8"))
    for name,expected in config["files"].items():
        if digest(folder/name)!=expected:
            raise ValueError("배포 파일 해시 오류: "+name)
    engine=folder/"road.engine"
    def check(path):
        runner=MaskRunner(path)
        with np.load(str(folder/"reference.npz")) as ref:
            for bgr,target,turn in zip(ref["bgr"],ref["logits"],ref["steering"]):
                np.testing.assert_allclose(runner.raw(bgr),target,rtol=.004,atol=.035)
                np.testing.assert_allclose(runner.turn,turn,rtol=.004,atol=.005)
        return runner
    with (folder/"road.onnx").open("rb") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if engine.is_file():
            try: return check(engine),config
            except (RuntimeError,ValueError,AssertionError): pass
        with tempfile.TemporaryDirectory(dir=str(folder)) as d:
            pending=Path(d)/"road.engine"
            _build_core(folder/"road.onnx",pending)
            runner=check(pending)
            os.replace(str(pending),str(engine))
            return runner,config


def overlay(frame,path,observation=None):
    view=frame.copy()
    if path:
        cv2.polylines(view,[np.rint(path).astype(np.int32)],False,(40,235,180),2)
    # The recording receives the unpainted image. Mark only the live preview.
    if observation is not None:
        center = (view.shape[1]-1)//2
        cv2.rectangle(view,(center-1,213),(center+2,223),(255,255,255),1)
        contact = observation.get("bottom_contact")
        if contact is not None:
            x = int(round(contact["x"]))
            cv2.line(view,(x,218),(x,223),(220,35,235),3)
    ok,encoded=cv2.imencode(".jpg",view)
    if not ok:
        raise ValueError("미리보기 인코딩 실패")
    return encoded.tobytes()


def collect_at_rest(ctl, moving, sent):
    """Run an approaching full collection after sustained zero PWM; keep Python's collector enabled."""
    if moving:
        ctl.idle_since_s = None
        return 0.
    since = getattr(ctl, "idle_since_s", None)
    if since is None:
        ctl.idle_since_s = sent
        return 0.
    if sent - since < .45 or not gc.isenabled():
        return 0.
    oldest_threshold = gc.get_threshold()[2]
    if oldest_threshold <= 0 or gc.get_count()[2] < max(1, (oldest_threshold + 1) // 2):
        return 0.
    start = time.monotonic()
    gc.collect(2)
    return 1000 * (time.monotonic() - start)


def follow(model,ctl,bgr,capture,pts,last_pts,number,speed,send):
    started=time.monotonic()
    if pts<=last_pts:
        ctl.stop("nonmonotonic_pts")
        send(capture,0.,0.,number)
        raise ValueError("새 카메라 프레임을 받지 못했습니다")
    # The optical filter and TensorRT consume the same immutable camera buffer independently.
    ink_job=ctl.start_ink(bgr,context=True)
    points,scores,road=model.predict(bgr)
    predicted=time.monotonic()
    ctl.frame_mask,ctl.frame_turn=model.mask,model.turn
    ctl.trace_ms=0.
    ctl.context_ms=0.
    strength,ink_ms,frame_marker=ink_job.result()
    ink_wait_ms=1000*(time.monotonic()-predicted)
    pair,status=ctl.step(bgr,speed,predicted,capture,strength,frame_marker)
    ctl.trace_ms+=ink_wait_ms
    done=time.monotonic()
    if pair is not None and not 0<=done-capture<.20:
        ctl.stop("stale_after_steering")
        pair=None
    requested=pair or (0.,0.)
    # The single dispatch boundary is shared with replay. Only the current frame can advance the tracks.
    left,right=send(capture,requested[0],requested[1],number)
    sent=time.monotonic()
    collection_ms = collect_at_rest(ctl, bool(left or right), sent)
    return dict(kind="frame",frame=number,mono_s=started,capture_mono_s=capture,camera_pts_ns=int(pts),
                pts_delta_ms=None if last_pts<0 else (pts-last_pts)*1e-6,predict_start_mono_s=started,
                predict_ms=1000*(predicted-started),predict_end_mono_s=predicted,control_mono_s=predicted,
                control_end_mono_s=done,context_ms=ctl.context_ms,marker_compute_ms=frame_marker[1],idle_collection_ms=collection_ms,trace_ms=ctl.trace_ms,ink_compute_ms=ink_ms,ink_wait_ms=ink_wait_ms,steer_ms=max(0.,1000*(done-predicted)-ctl.trace_ms),
                frame_age_ms=1000*(predicted-capture),command_sent_mono_s=sent,slider_pwm=float(speed),
                state="moving_command" if left or right else "hold",control_cause=ctl.cause,auto_state=ctl.cause,
                decision=ctl.choice,track_observation=ctl.observation,points_px=points.tolist(),point_prob=scores.tolist(),
                point_pass=(scores>=.6).tolist(),road_pass=bool(road>=.6),road_prob=float(road),
                reason=status,command_pwm=[left,right],policy_pwm=list(requested))
