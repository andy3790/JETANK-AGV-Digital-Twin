"""Verify an unpacked user ZIP through the actual notebook UI with a camera fixture and a memory-only motor."""
import argparse
import ast
import gzip
import hashlib
import json
import os
from pathlib import Path
import queue
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

import cv2
import numpy as np


def smoke(archive, real_clip, out, widget_deps=None, jetson=False):
    sys.modules["jetbot"]=None
    sys.modules["SCSCtrl"]=None
    if widget_deps:
        sys.path.append(str(widget_deps))
    import ipywidgets
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        with ZipFile(archive) as package:
            assert package.testzip() is None
            package.extractall(temp)
        kit=Path(temp)/"JETANK_Drive"
        sys.path.insert(0,str(kit))
        from drive_hardware import MaskRunner,MEAN,STD
        import mat_ui
        from mat_runtime import digest
        config=json.loads((kit/"drive.json").read_text(encoding="utf8"))
        assert set(config["files"])|{"drive.json"}=={f.name for f in kit.iterdir()}
        assert all(digest(kit/f)==sha for f,sha in config["files"].items())
        assert digest(kit/"road.onnx")==config["model_sha256"]
        for f in kit.glob("*.py"):
            source=f.read_text(encoding="utf8")
            if sys.version_info[:2]==(3,6):ast.parse(source)
            else:ast.parse(source,feature_version=(3,6))
        nb=json.loads((kit/"Drive.ipynb").read_text(encoding="utf8"))
        for cell in nb["cells"]:
            if cell["cell_type"]=="code":
                compile("".join(cell["source"]),"Drive.ipynb","exec")
        initial_s=reopen_s=None
        if jetson:
            from mat_runtime import prepare
            assert not (kit/"road.engine").exists()
            t=time.monotonic()
            runner,_=prepare(kit)
            initial_s=time.monotonic()-t
            del runner
            t=time.monotonic()
            runner,_=prepare(kit)
            reopen_s=time.monotonic()-t
        else:
            import onnxruntime as ort
            opt=ort.SessionOptions()
            opt.intra_op_num_threads=opt.inter_op_num_threads=1
            session=ort.InferenceSession(str(kit/"road.onnx"),opt,providers=["CPUExecutionProvider"])
            class CpuRunner(MaskRunner):
                def __init__(self): pass
                def raw(self,image):
                    x=(image[:,:,::-1].astype(np.float32)/255.-MEAN)/STD
                    logits,turn=session.run(None,{"image":np.ascontiguousarray(x.transpose(2,0,1)[None])})
                    self.turn=float(turn.item())
                    return logits[0]
            runner=CpuRunner()
        with np.load(str(kit/"reference.npz")) as ref:
            logit_error=turn_error=0.
            for bgr,logits,turn in zip(ref["bgr"],ref["logits"],ref["steering"]):
                output=runner.raw(bgr)
                np.testing.assert_allclose(output,logits,rtol=.004,atol=.035)
                np.testing.assert_allclose(runner.turn,turn,rtol=.004,atol=.005)
                logit_error=max(logit_error,float(np.abs(output-logits).max()))
                turn_error=max(turn_error,abs(runner.turn-float(turn.item())))
        if real_clip.suffix==".png":
            ink=cv2.imread(str(real_clip),cv2.IMREAD_COLOR)
        else:
            with ZipFile(real_clip) as clips:
                ink=cv2.imdecode(np.frombuffer(clips.read("frames/00000120.png"),np.uint8),cv2.IMREAD_COLOR)
        empty=np.full_like(ink,170)
        incoming=queue.Queue()
        written=queue.Queue()
        live_log=[]
        live_reader=[]
        class CameraFixture:
            def __init__(self):
                self.last_capture = None

            def read(self):
                item=incoming.get(timeout=15)
                if item is None: raise InterruptedError("fixture stop")
                frame,idx=item
                if self.last_capture is not None:
                    wait = self.last_capture + 1./21. - time.monotonic()
                    if wait > 0:
                        time.sleep(wait)
                self.last_capture = time.monotonic()
                return frame,self.last_capture,int(round(idx*1e9/21.))
            def close(self): pass
        def memory_motor(panel,token,log):
            live_log.append(log)
            reader,writer=os.pipe()
            child=SimpleNamespace(stdin=os.fdopen(writer,"wb",buffering=0),wait=lambda timeout:0)
            panel.child=child
            def read_pipe():
                with os.fdopen(reader,"rb") as stream:
                    for line in stream:
                        v=line.split()
                        written.put((len(v)==4 and int(v[-1]),float(v[1]),float(v[2])))
            thread=threading.Thread(target=read_pipe,daemon=True)
            live_reader.append(thread)
            thread.start()
            return thread
        kernel=SimpleNamespace(kernel=SimpleNamespace(io_loop=SimpleNamespace(add_callback=lambda f,*a:f(*a))))
        def give(panel,image,idx):
            panel.echo.value=time.monotonic()
            incoming.put((image,idx))
            frame,left,right=written.get(timeout=12)
            assert frame==idx
            return (left,right)
        # The fixture advances browser heartbeats explicitly; a desktop test needs no loopback socket.
        with patch("tornado.ioloop.PeriodicCallback.start",lambda timer:None),patch("tornado.ioloop.PeriodicCallback.stop",lambda timer:None),patch("IPython.get_ipython",return_value=kernel),patch.object(mat_ui,"prepare",return_value=(runner,config)),patch.object(mat_ui,"initialize_pose",lambda:None),patch.object(mat_ui,"Camera",CameraFixture),patch.object(mat_ui.Panel,"_motor",memory_motor):
            panel=mat_ui.Panel(kit)
            try:
                assert [w.description for w in (panel.start_button,panel.stop_button,panel.speed)]==["출발","정지","속도 (PWM)"]
                assert len(panel.view.children[0].children)==2 and panel.speed.value==.40
                panel.start_button.click()
                initial=[give(panel,ink,i) for i in (1,2,3)]
                assert [any(x) for x in initial]==[False,False,True],initial
                assert give(panel,empty,4)==(0.,0.)
                returns=[give(panel,ink,i) for i in (5,6,7)]
                assert [any(x) for x in returns]==[False,False,True]
                panel.speed.value=0.
                assert written.get(timeout=2)==(False,0.,0.)
                panel.speed.value=min(.60,config["hardware_max_pwm"])
                changed=[give(panel,ink,i) for i in (8,9,10)]
                assert [any(x) for x in changed]==[False,False,True] and max(changed[-1])<=panel.speed.value
                panel.stop_button.click()
                incoming.put(None)
                panel.thread.join(15)
                assert not panel.thread.is_alive() and panel.token.is_set() and written.empty()
                # Stop can end the loop immediately or interrupt Camera.read. Do not carry a fixture sentinel across cameras.
                try: leftover=incoming.get_nowait()
                except queue.Empty: pass
                else: assert leftover is None
                panel.start_button.click()
                again=[give(panel,ink,i) for i in (1,2,3)]
                assert [any(x) for x in again]==[False,False,True]
                panel.stop_button.click()
                incoming.put(None)
                panel.thread.join(15)
                assert not panel.thread.is_alive() and len(live_log)==2
                assert mat_ui.speed_notice(.45,.45)=="이 속도까지 실차 검증됨" and "초과" in mat_ui.speed_notice(.46,.45)
                for log,expected in zip(live_log,(10,3)):
                    log.thread.join(15)
                    with gzip.open(log.path,"rt",encoding="utf8") as source:
                        rows=[json.loads(s) for s in source]
                    assert rows[-1]["clips"]["frames"]==expected and rows[-1]["queue_dropped"]==0
                    with ZipFile(log.clips.path) as saved:
                        frame=cv2.imdecode(np.frombuffer(saved.read("frames/00000001.png"),np.uint8),1)
                        assert np.array_equal(frame,ink)
            finally:
                panel.close()
                if panel.thread and panel.thread.is_alive():
                    incoming.put(None)
                    panel.thread.join(15)
        result=dict(zip_sha256=digest(archive),model_sha256=config["model_sha256"],controller_sha256=config["controller_sha256"],files=len(config["files"])+1,
                    reference_max_logit_difference=logit_error,reference_max_turn_difference=turn_error,backend="JETANK TensorRT" if jetson else "PC CPU ONNX Runtime",first_engine_s=initial_s,reopen_s=reopen_s,motor="memory-only pipe",
                    captures=[10,3],fixture_fps=21.,fresh_start_frames=3,first_loss_zero=True,speed_zero_reset=True,manual_stop_latches=True,raw_png_roundtrip=True)
        out.write_text(json.dumps(result,indent=2),encoding="utf8")
        print(result)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    p.add_argument("clip",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--widget-deps",type=Path)
    p.add_argument("--jetson",action="store_true")
    a=p.parse_args()
    smoke(a.archive,a.clip,a.out,a.widget_deps,a.jetson)
