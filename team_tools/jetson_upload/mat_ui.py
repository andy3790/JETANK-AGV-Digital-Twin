"""Three controls for the original mat; the independent motor process owns the watchdog."""
import atexit
import json
import os
from pathlib import Path
import select
import subprocess
import sys
import threading
import time
import uuid
import cv2
from drive_hardware import Camera, initialize_pose
from mat_drive import MatDrive, limit_drive_speed
from mat_runtime import follow, overlay, prepare
from road_log import DriveLog


def speed_notice(speed, verified):
    if verified is None:
        return "실차 완주 검증 전"
    if speed>verified+.0001:
        return "검증 최고 PWM {:.2f} 초과".format(verified)
    if abs(speed-verified)<.0001:
        return "이 속도까지 실차 검증됨"
    return "실차 검증 최고 PWM {:.2f}".format(verified)


class Panel:
    def __init__(self,folder):
        import ipywidgets as widgets
        from IPython import get_ipython
        from tornado.ioloop import PeriodicCallback
        self.folder=Path(folder).resolve()
        self.runner,self.spec=prepare(self.folder)
        self.loop=get_ipython().kernel.io_loop
        self.start_button=widgets.Button(description="출발",button_style="success")
        self.stop_button=widgets.Button(description="정지",button_style="danger")
        self.speed=widgets.FloatSlider(description="속도 (PWM)",value=self.spec["default_pwm"],min=0.,
             max=self.spec["hardware_max_pwm"],step=.01,readout_format=".2f",continuous_update=True)
        self.notice=widgets.Label(value=speed_notice(self.speed.value,self.spec["verified_pwm"]))
        self.status=widgets.Label(value="정지")
        self.image=widgets.Image(format="jpeg",width=336,height=336)
        hidden=widgets.Layout(display="none")
        self.ping,self.echo=widgets.FloatText(layout=hidden),widgets.FloatText(layout=hidden)
        self.link=widgets.jsdlink((self.ping,"value"),(self.echo,"value"))
        self.heartbeat=PeriodicCallback(self._ping,400)
        self.heartbeat.start()
        self.view=widgets.VBox([widgets.HBox([self.start_button,self.stop_button]),self.speed,self.notice,self.status,self.image,self.ping,self.echo])
        self.lock=threading.Lock()
        self.thread=self.child=self.token=self.log=None
        self.closed=False
        self.speed_epoch=0
        self.start_button.on_click(lambda _:self.start())
        self.stop_button.on_click(lambda _:self.stop())
        self.speed.observe(self._speed,names="value")
        atexit.register(self.close)

    def _ping(self):
        self.ping.value=time.monotonic()

    def _speed(self,change):
        self.notice.value=speed_notice(change["new"],self.spec["verified_pwm"])
        if change["new"]==0:
            with self.lock:
                self.speed_epoch+=1
                if self.child and self.child.stdin and not self.child.stdin.closed:
                    try: os.write(self.child.stdin.fileno(),"{:.9f} 0 0\n".format(time.monotonic()).encode("ascii"))
                    except OSError: pass

    def start(self):
        with self.lock:
            if self.closed or (self.thread and self.thread.is_alive()):return
            self.token=threading.Event()
            self.started=time.monotonic()
            self.status.value="새 영상 확인 중"
            self.thread=threading.Thread(target=self._run,args=(self.token,),daemon=True)
            self.thread.start()

    def stop(self):
        with self.lock:
            if self.token: self.token.set()
            if self.child and self.child.stdin and not self.child.stdin.closed:
                self.child.stdin.close()
        if self.log:
            self.log.mark("user_stop",{})
        self.status.value="정지"

    def close(self):
        self.closed=True
        self.stop()
        self.heartbeat.stop()
        self.link.unlink()

    def _motor(self,token,log):
        read_fd,write_fd=os.pipe()
        try:
            with self.lock:
                if token.is_set(): raise InterruptedError("정지")
                self.child=subprocess.Popen([sys.executable,"-B","-u",str(self.folder/"drive_hardware.py"),"--motor",str(self.folder/"road.engine"),str(write_fd)],
                    stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,pass_fds=(write_fd,),bufsize=0,start_new_session=True)
                os.set_blocking(self.child.stdin.fileno(),False)
        except BaseException:
            os.close(read_fd)
            raise
        finally: os.close(write_fd)
        stream=os.fdopen(read_fd,"rb",buffering=0)
        try:
            deadline=time.monotonic()+25
            while not token.is_set() and time.monotonic()<deadline:
                if select.select([stream],[],[],.1)[0]:
                    msg=stream.readline()
                    if msg.strip()!=b"READY": raise RuntimeError(msg.decode("utf8","replace") or "모터 준비 실패")
                    break
            else: raise RuntimeError("모터 준비 대기 종료")
        except BaseException:
            stream.close()
            raise
        def read():
            with stream:
                for line in stream:
                    try: log.add(json.loads(line.decode("utf8")))
                    except ValueError: pass
        thread=threading.Thread(target=read,daemon=True)
        thread.start()
        return thread

    def _paint(self,token,jpeg,text):
        if self.token is token and not token.is_set() and not self.closed:
            self.status.value=text
            if jpeg: self.image.value=jpeg

    def _run(self,token):
        cam=log=motor_reader=ctl=None
        number=0
        reason="사용자 정지"
        try:
            initialize_pose()
            if token.is_set():return
            cam=Camera()
            ctl=MatDrive(self.spec["steering"])
            hdr=dict(mode="drive",run_id=uuid.uuid4().hex,run_start_mono_s=self.started,controller="auto",
                     model_onnx_sha256=self.spec["model_sha256"],controller_sha256=self.spec["controller_sha256"],
                     control_space="image",max_age_s=.20,lease_s=.18,segment_start_slider_pwm=self.speed.value,
                     capture_clips=True,session_split="unassigned")
            log=DriveLog(self.folder/"logs",hdr,[self.folder/n for n in ("drive.json","road.onnx","mat_drive.py")],lambda *_:None)
            self.log=log
            log.clips.capture_all=True
            log.thread.start()
            motor_reader=self._motor(token,log)
            last_pts=-1
            last_ui=0.
            epoch=self.speed_epoch
            def send(captured,left,right,frame):
                with self.lock:
                    if token.is_set() or self.child is None or self.child.stdin.closed: raise InterruptedError("정지")
                    now=time.monotonic()
                    if now-max(self.started,self.echo.value)>3.: raise RuntimeError("조작 화면 연결 끊김")
                    if epoch!=self.speed_epoch or self.echo.value<self.started or not 0<=now-captured<.20: left=right=0.
                    left,right=limit_drive_speed(left,right,self.speed.value)
                    os.write(self.child.stdin.fileno(),"{:.9f} {:.6f} {:.6f} {}\n".format(captured,left,right,frame).encode("ascii"))
                    return round(left,6),round(right,6)
            while not token.is_set():
                frame,captured,pts=cam.read()
                with self.lock:
                    if epoch!=self.speed_epoch:
                        ctl.stop("speed_zero")
                        epoch=self.speed_epoch
                    speed=self.speed.value
                number+=1
                row=follow(self.runner,ctl,frame,captured,pts,last_pts,number,speed,send)
                last_pts=pts
                log.frame(row,frame,{})
                if time.monotonic()-last_ui>=.25:
                    self.loop.add_callback(self._paint,token,overlay(frame,ctl.path,ctl.observation),row["reason"])
                    last_ui=time.monotonic()
        except InterruptedError: pass
        except Exception as exc: reason=str(exc)
        finally:
            with self.lock:
                child,self.child=self.child,None
                if child and not child.stdin.closed:child.stdin.close()
            if child:
                try: child.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    child.terminate();child.wait(timeout=3)
            if motor_reader: motor_reader.join(timeout=1)
            if cam:cam.close()
            if ctl:ctl.close()
            if log:
                try:
                    log.finish(reason,run_frames=number)
                    log.thread.join()
                    if log.unavailable: reason+=" · 기록 저장 실패"
                finally: self.log=None
            self.loop.add_callback(self._finished,token,reason)

    def _finished(self,token,reason):
        if self.token is token and not self.closed:
            self.status.value="정지 · "+reason
