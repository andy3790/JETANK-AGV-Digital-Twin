"""Pace the motor-isolated study in a real IPython kernel and drain JPEG widget messages on IOPub."""
import argparse
import json
from pathlib import Path
from queue import Empty
import time
from jupyter_client import KernelManager


def run(folder,kit,name,cycles,seconds):
    status=folder/(name+".kernel-status.json")
    status.write_text("{}",encoding="utf8")
    kernel=KernelManager(kernel_name="python3")
    kernel.start_kernel(cwd=str(folder))
    client=kernel.client()
    client.start_channels()
    shown=payload=0
    begin=time.monotonic()
    try:
        client.wait_for_ready(timeout=90)
        code="""from pathlib import Path
import json,sys,threading,traceback,os
import ipywidgets as widgets
from IPython.display import display
from tornado.ioloop import PeriodicCallback
folder=Path(%r); kit=Path(%r); state=Path(%r)
sys.path.insert(0,str(folder))
from benchmark_mat_drive import bench
image=widgets.Image(format="jpeg",width=336,height=336)
notice=widgets.Label(value="재생")
ping=widgets.FloatText(layout=widgets.Layout(display="none"))
view=widgets.VBox([widgets.HBox([widgets.Button(description="출발"),widgets.Button(description="정지")]),widgets.FloatSlider(value=.40,min=0.,max=1.),notice,image,ping])
display(view)
loop=get_ipython().kernel.io_loop
def paint(jpeg,reason):
    image.value=jpeg
    notice.value=reason
def render(jpeg,reason):loop.add_callback(paint,jpeg,reason)
def heartbeat():
    import time
    ping.value=time.monotonic()
timer=PeriodicCallback(heartbeat,400);timer.start()
def work():
    try:
        bench(folder,kit,%r,%d,%d,render)
        result={"ok":True}
    except BaseException:result={"ok":False,"error":traceback.format_exc()}
    nxt=state.with_suffix(".tmp")
    nxt.write_text(json.dumps(result),encoding="utf8")
    os.replace(str(nxt),str(state))
threading.Thread(target=work,daemon=True).start()""" % (str(folder),str(kit),str(status),name,cycles,seconds)
        msg=client.execute(code,store_history=False)
        limit=max(seconds,cycles*180)+360
        last_state={}
        while time.monotonic()-begin<limit:
            try:event=client.get_iopub_msg(timeout=1)
            except Empty:event=None
            if event is not None:
                content=event["content"]
                if event.get("msg_type")=="error" and event.get("parent_header",{}).get("msg_id")==msg:
                    raise RuntimeError(str(content.get("evalue")))
                buffers=event.get("buffers",[])
                if buffers:
                    size=sum(len(v) for v in buffers)
                    if size>512:shown+=1;payload+=size
            last_state=json.loads(status.read_text(encoding="utf8"))
            if last_state:break
            if not kernel.is_alive():raise RuntimeError("Notebook kernel exited")
        if not last_state.get("ok"):raise RuntimeError(last_state.get("error","Notebook benchmark timed out"))
        if shown==0:raise RuntimeError("No JPEG widget buffers reached the IOPub client")
        report=folder/("bench_"+name+".json")
        result=json.loads(report.read_text(encoding="utf8"))
        result["widget_updates_received"]=shown
        result["widget_bytes_received"]=payload
        pending=report.with_suffix(".widget.tmp")
        pending.write_text(json.dumps(result),encoding="utf8")
        pending.replace(report)
    finally:
        client.stop_channels()
        kernel.shutdown_kernel(now=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path);parser.add_argument("kit",type=Path);parser.add_argument("name")
    parser.add_argument("--cycles",type=int,default=3);parser.add_argument("--seconds",type=int,default=0)
    args=parser.parse_args();run(args.folder,args.kit,args.name,args.cycles,args.seconds)
