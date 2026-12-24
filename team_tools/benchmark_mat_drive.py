"""Input-paced JETANK benchmark with the deployed policy, PNG recorder and motor watchdog."""
import argparse
import gzip
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
from zipfile import ZipFile
import cv2
import numpy as np


def atomic(path,value):
    pending=path.with_suffix(".pending")
    pending.write_text(json.dumps(value,allow_nan=False),encoding="utf8")
    os.replace(str(pending),str(path))


class Unpowered:
    def stop(self): pass
    def set_motors(self,left,right): pass


class Recording:
    """Rotate only the long soak's PNG archives. Inference, control, dispatch and pacing continue."""
    def __init__(self,folder,name):
        self.folder,self.name=folder,name
        self.current=None
        self.parts,self.finishers,self.errors=[],[],[]
        self.audit=tempfile.TemporaryDirectory(prefix="jetank-audit-",dir=str(folder))
        self.pending=[]
        self.lock=threading.Lock()
        self.frames=0
        self.rotate()

    def rotate(self):
        from road_log import DriveLog
        tmp=tempfile.TemporaryDirectory(prefix="jetank-bench-",dir=str(self.folder))
        meta=dict(mode="drive",run_id=self.name+"-"+str(len(self.finishers)),session_split="unassigned",capture_clips=True)
        log=DriveLog(Path(tmp.name),meta,[],lambda *_:None)
        log.clips.capture_all=True
        log.thread.start()
        with self.lock:
            old=self.current
            self.current=(log,tmp)
        if old:self.retire(old)

    def retire(self,item):
        log,tmp=item
        expected=self.frames
        self.frames=0
        log.finish("bench",run_frames=expected)
        def close():
            try:
                log.thread.join()
                # Live Panel never replays its own journal while driving. Park the small compressed
                # journal and release the PNG archive; validate the footer after timed dispatch stops.
                journal=Path(self.audit.name)/(Path(tmp.name).name+".jsonl.gz")
                os.replace(str(log.path),str(journal))
                self.pending.append((journal,expected,log.dropped,log.unavailable))
            except Exception as exc:self.errors.append(str(exc))
            finally:tmp.cleanup()
        thread=threading.Thread(target=close)
        self.finishers.append(thread)
        thread.start()

    def event(self,row):
        with self.lock:
            self.current[0].add(row)

    def frame(self,row,img):
        self.current[0].frame(row,img,{})
        self.frames+=1

    def finish(self):
        self.retire(self.current)
        for t in self.finishers:t.join()
        try:
            if self.errors:raise RuntimeError(str(self.errors))
            for journal,expected,dropped,unavailable in self.pending:
                last=None
                with gzip.open(str(journal),"rb") as f:
                    for last in f:pass
                if not last:raise RuntimeError("Missing journal")
                tail=json.loads(last.decode("utf8"))
                if tail["kind"]!="end":raise RuntimeError("Missing journal footer")
                clips=tail.get("clips") or {}
                self.parts.append(dict(expected=expected,frames=clips.get("frames",0),
                    dropped=clips.get("dropped",0),dropped_log=dropped,
                    error=clips.get("error") or ("unavailable" if unavailable else None)))
            return self.parts
        finally:
            self.audit.cleanup()


def timed_run(folder,kit,name,model,config,frames,images,seconds,display_frame):
    from drive_hardware import motor_worker
    from mat_runtime import follow,overlay
    from mat_drive import MatDrive
    record=Recording(folder,name)
    events=[]
    started=threading.Event()
    worker_errors=[]
    def report(action,reason,frame,captured,left,right,deadline):
        row=dict(kind="motor",mono_s=time.monotonic(),action=action,reason=reason,frame=frame,capture_mono_s=captured,left_pwm=left,right_pwm=right,deadline_mono_s=deadline)
        events.append(row)
        record.event(row)
        if reason=="startup":started.set()
    read,write=os.pipe()
    def consume():
        try:
            with os.fdopen(read,"rb",buffering=0) as stream,open(os.devnull,"w") as sink:
                motor_worker(stream,kit/"road.engine",robot_factory=Unpowered,status=sink,report=report)
        except BaseException as exc:worker_errors.append(str(exc));started.set()
    worker=threading.Thread(target=consume)
    worker.start()
    ctl=MatDrive(config["steering"])
    samples,available_at,pts_at=[],[],[]
    times=np.array([r["capture_mono_s"] for r in frames])
    period=float(times[-1]-times[0]+np.median(np.diff(times)))
    camera_pts=np.array([r["camera_pts_ns"] for r in frames],dtype=np.int64)
    pts_period=int(camera_pts[-1]-camera_pts[0]+np.median(np.diff(camera_pts)))
    last_pts=-1
    i=0
    idle_collections=[]
    late_input=payload=0
    last_ui=0.
    def send(captured,left,right,idx):
        os.write(write,("{:.9f} {:.6f} {:.6f} {}\n".format(captured,left,right,idx)).encode("ascii"))
        return round(left,6),round(right,6)
    try:
        if not started.wait(8) or worker_errors:raise RuntimeError("Unpowered sink could not start: "+str(worker_errors))
        t0=time.monotonic()+.12
        while True:
            cycle,j=divmod(i,len(frames))
            source,img=frames[j],images[j]
            captured=float(t0+cycle*period+(times[j]-times[0]))
            if (not seconds and cycle) or (seconds and captured-t0>=seconds):break
            if seconds and j==0 and cycle:record.rotate()
            ready=captured+max(0.,source["predict_start_mono_s"]-source["capture_mono_s"])
            available_at.append(ready)
            pause=ready-time.monotonic()
            if pause>0:time.sleep(pause)
            pts=source["camera_pts_ns"]+cycle*pts_period
            if pts<=last_pts and j==0:pts=last_pts+1
            pts_at.append(int(pts))
            row=follow(model,ctl,img,captured,pts,last_pts,i+1,float(source["slider_pwm"]),send)
            last_pts=pts
            if row.get("idle_collection_ms", 0.) > 0.:
                idle_collections.append(dict(frame=i+1,ms=row["idle_collection_ms"],pwm=list(row["command_pwm"])))
                if any(row["command_pwm"]):
                    raise RuntimeError("Idle collection during an active motor command")
            late_input+=int(row["predict_start_mono_s"]-captured>=.2)
            record.frame(row,img)
            if time.monotonic()-last_ui>=.25:
                jpeg=overlay(img,ctl.path)
                payload+=len(jpeg)
                if display_frame:display_frame(jpeg,row["reason"])
                last_ui=time.monotonic()
            samples.append([row["predict_ms"],row["trace_ms"],row["steer_ms"],1000*(row["command_sent_mono_s"]-captured),float(getattr(ctl,"context_ms",0.))])
            i+=1
        if seconds:
            remaining=t0+seconds-time.monotonic()
            if remaining>0:time.sleep(remaining)
        active_s=time.monotonic()-t0
    finally:
        os.close(write)
        worker.join(5)
        ctl.close()
        parts=record.finish()
    if worker.is_alive() or worker_errors:raise RuntimeError("Unpowered sink failed: "+str(worker_errors))
    expire=[e for e in events if e["reason"]=="lease_expired"]
    forced=sum(1 for e in expire if e["frame"] and e["frame"]<len(available_at) and available_at[e["frame"]]>=e["deadline_mono_s"])
    # A camera frame is consecutive if its PTS advance is within half a frame period of the configured 21 Hz.
    gap_events=[e for e in expire if e["frame"] and e["frame"]<len(pts_at) and pts_at[e["frame"]]-pts_at[e["frame"]-1]>1.5e9/21]
    regular=[e for e in expire if e not in gap_events and e["frame"] and e["frame"]<len(available_at)
             and available_at[e["frame"]]<e["deadline_mono_s"]]
    regular_processing=len(regular)
    incidents=[]
    for event in regular:
        after=event["frame"]
        incidents.append(dict(prior_frame=after,next_frame=after+1,next_source_frame=frames[after%len(frames)]["frame"],
            ready_before_deadline_ms=1000*(event["deadline_mono_s"]-available_at[after]),
            prior_capture_to_send_ms=samples[after-1][3],next_capture_to_send_ms=samples[after][3],
            next_inference_ms=samples[after][0],next_trace_ms=samples[after][1],next_steer_ms=samples[after][2]))
    acknowledged={e["frame"] for e in events if e["frame"] is not None and e["reason"] in ("zero_command","fresh_command","stale_capture")}
    a=np.asarray(samples)
    measured=dict(frames=len(samples),active_s=active_s,quantiles_ms={k:np.percentile(a[:,j],[50,95,99]).tolist() for j,k in enumerate(("inference","trace","steering","capture_to_send","context"))},
                expires=len(expire),input_gap_expiries=forced,processing_expiries=len(expire)-forced,late_frames=int((a[:,3]>=200).sum()),
                normal_input_processing_expiries=regular_processing,normal_expiry_details=incidents,with_missing_camera_frame=len(gap_events),
                stale_before_inference=late_input,acknowledged_frames=len(acknowledged),ui_jpeg_bytes=payload,idle_collections=idle_collections,
                recording_complete=all(q["frames"]==q["expected"] and not (q["error"] or q["dropped"] or q["dropped_log"]) for q in parts),archives=parts)
    return measured,a


def bench(folder,kit,name,cycles,seconds,display_frame=None):
    sys.modules["jetbot"]=None
    sys.modules["SCSCtrl"]=None
    sys.path.insert(0,str(kit))
    from mat_runtime import prepare
    cv2.setNumThreads(1)
    manifest_path=folder/"benchmark_inputs.json"
    plan=json.loads(manifest_path.read_text(encoding="utf8")) if manifest_path.is_file() else {}
    session=plan.get("session", "60a351bb")
    if not session.isalnum():
        raise ValueError("Invalid session identifier")
    source=next(folder.glob("*"+session+".jsonl.gz"))
    with gzip.open(str(source),"rt",encoding="utf8") as stream:
        rows=[json.loads(line) for line in stream]
    frames=[r for r in rows if r["kind"]=="frame"]
    expected=int(plan.get("frame_count",1444))
    if len(frames)!=expected or len({r["frame"] for r in frames})!=expected:
        raise ValueError("Incomplete benchmark log")
    with ZipFile(str(next(folder.glob("*"+session+".clips.zip")))) as z:
        manifest=json.loads(z.read("manifest.json").decode("utf8"))
        entries={r["frame"]:r for r in manifest["frames"]}
        if manifest["run_id"]!=rows[0]["run_id"]:
            raise ValueError("Benchmark video and log belong to different sessions")
        images=[]
        for r in frames:
            ref=entries[r["frame"]]
            if ref["camera_pts_ns"]!=r["camera_pts_ns"] or ref["capture_mono_s"]!=r["capture_mono_s"]:
                raise ValueError("Camera time mismatch")
            images.append(cv2.imdecode(np.frombuffer(z.read(ref["image"]),np.uint8),cv2.IMREAD_COLOR))
    model,config=prepare(kit)
    for img in images[:10]:model.predict(img)
    results=[]
    arrays=[]
    start=time.monotonic()
    for idx in range(1 if seconds else cycles):
        result,a=timed_run(folder,kit,name+"-"+str(idx),model,config,frames,images,seconds,display_frame)
        results.append(result)
        arrays.append(a.astype(np.float32))
        all_samples=np.concatenate(arrays)
        pooled={k:np.percentile(all_samples[:,j],[50,95,99]).tolist() for j,k in enumerate(("inference","trace","steering","capture_to_send","context"))}
        np.savez_compressed(str(folder/("latency_"+name+".npz")),**{"run_"+str(i+1):v for i,v in enumerate(arrays)})
        atomic(folder/("bench_"+name+".json"),dict(name=name,model=config["model_sha256"],controller=config["controller_sha256"],
              actual_jetson=True,physical_motors=False,display="Jupyter image widget with local IOPub client" if display_frame else "JPEG encoder, no notebook client",
              elapsed_s=time.monotonic()-start,pooled_ms=pooled,cycles=results))
        print(name,idx+1,result["frames"],result["quantiles_ms"]["capture_to_send"],result["processing_expiries"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("folder",type=Path);p.add_argument("kit",type=Path);p.add_argument("name")
    p.add_argument("--cycles",type=int,default=3);p.add_argument("--seconds",type=int,default=0)
    a=p.parse_args();bench(a.folder,a.kit,a.name,a.cycles,a.seconds)
