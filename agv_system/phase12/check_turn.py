"""Linux worker pipe integration with an in-memory motor, no device access."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

def check():
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        for side,sign in (("LEFT",-1),("RIGHT",1)):
            code = """
import sys
from pathlib import Path
import contextlib
sys.path[:0]=["agv_system/phase12","agv_system/phase11"]
import worker
@contextlib.contextmanager
def dummy(*a):
    yield
worker.motor_lock=dummy
worker.run(Path(sys.argv[1]),sys.argv[2],None,.44,mock=True,
           pivot=dict(mode="pivot",side=sys.argv[2],degrees=180))
"""
            watch = folder/(side+".watch")
            watch.write_text("{} seen".format(time.monotonic()))
            with (folder/(side+".log")).open('w') as log:
                proc = subprocess.Popen([sys.executable,"-B","-u","-c",code,temp,side],
                                        stdin=subprocess.PIPE,stderr=log,stdout=subprocess.PIPE)
                try:
                    import ast
                    time.sleep(.35)
                    begin = time.monotonic()
                    angle = 0.
                    for i in range(220):
                        stamp = time.monotonic()
                        tmp = folder/(side+".tmp")
                        tmp.write_text("{} seen".format(stamp))
                        os.replace(str(tmp),str(watch))
                        proc.stdin.write(("PIVOT {} {} {}\n".format(stamp,sign*angle,i+3)).encode("ascii"))
                        proc.stdin.flush()
                        if angle >= 178.5:
                            break
                        angle += 1.5 if angle<164 else .75
                        time.sleep(.05)
                    proc.wait(timeout=3)
                    print(proc.stdout.read().decode()[:155])
                    assert proc.returncode==0 and (folder/(side+".done")).read_text()=="finish"
                    line, = [row for row in (folder/(side+".log")).read_text().splitlines() if row.startswith("TRACE ")]
                    trace = ast.literal_eval(line[6:])
                    assert trace[0][1]=="startup" and trace[-1][1]=="worker_exit" and trace[-1][5:7]==(0.,0.)
                    assert len(trace)==i+2
                    assert all(q[1]=="fresh_command" and q[5]==-q[6] and q[5]*sign in (.34,.44) for q in trace[1:-1])
                    print("MOCK",side,i,"ZERO",trace[-1][5:7],round(time.monotonic()-begin,3))
                finally:
                    if proc.poll() is None:
                        proc.stdin.close()
                        proc.wait(timeout=3)

def redirect():
    """A live-style target over the worker pipe using only a Fake motor."""
    from .agent import proof
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        code = """
import sys,contextlib
from pathlib import Path
sys.path[:0]=["agv_system/phase12","agv_system/phase11"]
import worker
@contextlib.contextmanager
def dummy(*a):
    yield
worker.motor_lock=dummy
worker.run(Path(sys.argv[1]),"tap","home",.75,mock=True,redirect_limit=1.)
"""
        log = folder/"tap.log"
        watch = folder/"tap.watch"
        watch.write_text("{} seen".format(time.monotonic()))
        with log.open("w") as out:
            proc = subprocess.Popen([sys.executable,"-B","-u","-c",code,temp],
                                    stdin=subprocess.PIPE,stderr=out,stdout=subprocess.PIPE)
            try:
                time.sleep(.35)
                for i in range(200):
                    stamp = time.monotonic()
                    tmp = watch.with_suffix(".tmp")
                    tmp.write_text("{} seen".format(stamp))
                    os.replace(str(tmp),str(watch))
                    if i==10:
                        (folder/"tap.target").write_text("{} orange".format(stamp))
                    if (folder/"tap.done").exists():
                        break
                    color = "orange" if i<50 else "-"
                    line = "ROAD {} .75 .75 {} {} -\n".format(stamp,i+3,color)
                    proc.stdin.write(line.encode("ascii"))
                    proc.stdin.flush()
                    time.sleep(.05)
                proc.wait(timeout=3)
            finally:
                if proc.poll() is None:
                    proc.stdin.close()
                    proc.wait(timeout=3)
        assert proc.returncode==0 and (folder/"tap.done").read_text()=="finish",log.read_text()[-300:]
        assert (folder/"tap.choice").read_text()=="orange direct orange"
        assert proof(log) and "0.28," in log.read_text()
        print("MOCK ROAD home -> orange 0.75 / 0.28 / ZERO")


if __name__=="__main__":
    check()
    redirect()
