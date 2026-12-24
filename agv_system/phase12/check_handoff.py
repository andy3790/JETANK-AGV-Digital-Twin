"""Jetson camera + TensorRT handoff benchmark. Stationary camera, synthetic yaw,
in-memory tracks only. Run without the motor device group, from the mounted project root in Docker.
"""
from ast import literal_eval
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import os
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE),str(HERE.parent/"phase11")]
import worker


def fixture(cam,done,spec,clock,emit,stable,gain):
    # Simulate 180 deg left, without modifying the road camera or the motor gate.
    first = None
    for i in range(220):
        _,ts,pts = cam.read()
        if done.exists():
            stable(cam,done,pts)
            return
        if i>=3:
            if first is None:
                first=ts
            emit("PIVOT",ts,-min(180.,(ts-first)*38.),i,flush=True)
    raise AssertionError("fixture timeout")


def check():
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root/"jetson9d").symlink_to(worker.ROOT/"jetson9d")
        folder = root/"phase11"
        folder.mkdir()
        watch = folder/"turn.watch"
        begin = time.monotonic()
        watch.write_text("{} seen".format(begin))
        spec = dict(mode="pivot",degrees=180,side="LEFT")
        (folder/"turn.route").write_text(json.dumps(dict(
            profile="pivot_only",run="turn",accepted_at=begin,cruise=.44,pivot=spec,follow=.75)))
        procs = []
        release = None
        with (folder/"turn-motor.log").open("w") as log, (folder/"turn-view.log").open("w") as out:
            try:
                for mode in ("camera","filter","mockroad"):
                    args = ([sys.executable,"-B","-u",str(Path(__file__).resolve()),mode,tmp,"0.44","turn"]
                            if mode!="filter" else ["grep","-E","--line-buffered","^(ROAD|PIVOT|RESUME) "])
                    proc = subprocess.Popen(args,stdin=procs[-1].stdout if procs else subprocess.DEVNULL,
                                            stdout=subprocess.PIPE if mode!="mockroad" else None,
                                            stderr=log if mode=="mockroad" else out)
                    if mode=="filter":
                        procs[-1].stdout.close()
                    procs.append(proc)
                while time.monotonic()-begin<30. and procs[-1].poll() is None:
                    now = time.monotonic()
                    if release is None and (folder/"turn.rest").exists() and (folder/"turn.released").exists():
                        time.sleep(.1)  # emulate a 10 Hz supervisor reply after rest
                        release = now = time.monotonic()
                        plan = dict(run="road",green="STRAIGHT",red="STRAIGHT")
                        (folder/"road.route").write_text(json.dumps(dict(profile="destination_only",
                            plan=plan,goal="red",cruise=.75,departure="blue",direction="ccw",accepted_at=now)))
                        watch = folder/"road.watch"
                    state = "cancel" if release and now-release>.85 else "seen"
                    tmpwatch = watch.with_suffix(".tmp")
                    tmpwatch.write_text("{} {}".format(now,state))
                    os.replace(str(tmpwatch),str(watch))
                    if release and not (folder/"turn.next").exists():
                        (folder/"turn.next").write_text("road")
                    time.sleep(.015)
                assert procs[-1].wait(timeout=4)==0
                # Like drive.sh's final cat, drain camera output after cancellation.
                procs[1].communicate(timeout=4)
                assert procs[1].returncode==0 and procs[0].wait(timeout=4)==0
                def events(tag):
                    return literal_eval(next(x[6:] for x in (folder/(tag+"-motor.log")).read_text().splitlines()
                                             if x.startswith("TRACE ")))
                turn,road = events("turn"),events("road")
                assert (folder/"turn.done").read_text()=="finish"
                assert turn[-1][1]=="worker_exit" and road[-1][1]=="worker_exit"
                assert road[1][1]=="fresh_command" and road[1][2]>=3 and road[1][3]>release
                assert (folder/"road.done").read_text()=="cancel"
                print("MOCK_ONLY setup %.3f zero_to_echo %.3f echo_to_road %.3f gap %.3f road_commands %d" %
                      (turn[1][4]-begin,release-turn[-1][4],road[1][4]-release,road[1][4]-turn[-1][4],len(road)-2))
            except BaseException:
                for f in folder.glob("*.log"):
                    print(f.name, f.read_text(errors="replace")[-420:])
                raise
            finally:
                for p in procs:
                    if p.poll() is None:
                        p.terminate()
                        p.wait(timeout=3)


if __name__=="__main__":
    if len(sys.argv)==1:
        check()
    elif len(sys.argv)==5 and sys.argv[1] in ("camera","mockroad"):
        worker.ROOT = Path(sys.argv[2])
        worker.observe = fixture
        worker.main()
    else:
        raise SystemExit("camera and motor double only")
