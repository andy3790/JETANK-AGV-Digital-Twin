"""Replay the recorded robot images, direction, time, and raw heads; no motors or synthetic replacement frames."""
import argparse
import gzip
import io
import json
import os
from pathlib import Path

if __package__:
    from .report_fonts import malgun
else:
    from report_fonts import malgun
import sys
import time
from zipfile import ZipFile
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def run(a):
    sys.path.insert(0,str(a.upload))
    from jetank_setup import make_controller,drive_step,reference
    with gzip.open(a.log,"rt",encoding="utf8") as handle: records=[json.loads(l) for l in handle]
    header=records[0];frames={r["frame"]:r for r in records if r["kind"]=="frame"}
    marks=json.loads(a.annotations.read_text(encoding="utf8"))
    annotations={n:(lo,hi) for n,lo,hi in marks["intervals"]}
    assert marks["run_id"]==header["run_id"] and header["model_onnx_sha256"]==reference(a.upload)["onnx_sha256"]
    ctl=make_controller("junction",a.upload,a.upload/"absent_calibration.json",reference(a.upload),direction=header["direction"])
    comparisons=[];photos={};sequence=[];latency=[]
    with ZipFile(a.clips) as z:
        manifest=json.loads(z.read("manifest.json"));assert manifest["run_id"]==header["run_id"] and manifest["split"]=="test"
        for im in manifest["frames"]:
            n=im["frame"]
            if n not in frames:continue
            q=frames[n];assert im["camera_pts_ns"]==q["camera_pts_ns"]
            rgb=np.array(Image.open(io.BytesIO(z.read(im["image"]))).convert("RGB"));xy=np.asarray(q["points_px"],np.float32)
            begin=time.perf_counter()
            cmd,_=drive_step(ctl,rgb[:,:,::-1],xy,np.array(q["point_prob"],np.float32),q["road_prob"],q["slider_pwm"],q["control_mono_s"],q["capture_mono_s"])
            latency.append((time.perf_counter()-begin)*1000.)
            v=ctl.junction_stats
            u=float(v["used_points"][0][0]);gate=v["used_confidence"][0]>=.60 and v["used_road"]>=.60
            sequence.append(dict(frame=n,raw_x=float(xy[0,0]),raw_near=q["point_prob"][0],raw_road=q["road_prob"],raw_pwm=q["command_pwm"],
                corrected_x=u,corrected_near=v["used_confidence"][0],corrected_road=v["used_road"],new_pwm=list(cmd or (0.,0.)),
                new_cause=ctl.cause,raw_turn=v["turn"],new_turn=ctl.policy.choice.get("normalized_turn") if cmd and ctl.policy.choice else None,
                bands=v["rows"],gate=bool(gate)))
            if n in annotations:
                lo,hi=annotations[n];old=q["point_pass"][0] and q["road_pass"]
                accept=lambda x:lo-.5<=x<=hi+.5
                comparisons.append(dict(frame=n,interval=[lo,hi],raw_x=float(xy[0,0]),new_x=u,raw_on=bool(accept(xy[0,0])),
                    new_on=accept(u),raw_visible=old,new_visible=bool(gate),raw_pwm=q["command_pwm"],new_pwm=list(cmd or (0.,0.))))
            if n in (607,625,650,662,670,697):photos[n]=rgb
    group={}
    for label,items in (("approach",[r for r in comparisons if r["frame"]<670]),("stopped",[r for r in comparisons if r["frame"]>=670]),("all",comparisons)):
        group[label]=dict(n=len(items),raw_on=sum(r["raw_on"] for r in items),new_on=sum(r["new_on"] for r in items),
            raw_on_and_visible=sum(r["raw_on"] and r["raw_visible"] for r in items),new_on_and_visible=sum(r["new_on"] and r["new_visible"] for r in items))
    a.output.mkdir(exist_ok=True,parents=True)
    doc=dict(run_id=header["run_id"],input="identical fixed RGB, actual engine outputs and timestamps; hypothetical commands",drive_frames=len(sequence),pc_control_time_ms={"p50":float(np.median(latency[1:])),"p95":float(np.percentile(latency[1:],95))},groups=group,marks=comparisons,frames=sequence)
    (a.output/"field_replay.json").write_text(json.dumps(doc,indent=1),encoding="utf8")
    fontfile=malgun()
    font=lambda size:ImageFont.truetype(str(fontfile),size) if fontfile.exists() else ImageFont.load_default()
    sheet=Image.new("RGB",(1026,768),"#f8faf9");pen=ImageDraw.Draw(sheet)
    pen.text((18,8),"실차 카메라  |  노란 S자에서 외곽선 합류부까지",font=font(30),fill="#152e34")
    pen.text((18,56),"주황 원  기록된 근점     청록 십자  보정 근점     노란 선  검수한 외곽선 폭",font=font(20),fill="#29434d")
    for i,(n,rgb) in enumerate(photos.items()):
        q=next(v for v in comparisons if v["frame"]==n);x=14+(i%3)*337;y=97+(i//3)*330
        dim=290;im=Image.fromarray(rgb).resize((dim,dim),Image.Resampling.LANCZOS);dr=ImageDraw.Draw(im);scale=dim/224
        yy=200.5*scale;lo,hi=q["interval"]
        dr.line((lo*scale,yy+12,hi*scale,yy+12),fill="#ffe644",width=5)
        old=q["raw_x"]*scale;new=q["new_x"]*scale
        dr.ellipse((old-8,yy-8,old+8,yy+8),outline="#fa7d23",width=4)
        dr.line((new-8,yy,new+8,yy),fill="#22efe2",width=3);dr.line((new,yy-8,new,yy+8),fill="#22efe2",width=3)
        sheet.paste(im,(x,y));pen.text((x,y+294),"프레임 %d   근점 %.0f → %.0f px"%(n,q["raw_x"],q["new_x"]),font=font(17),fill="#213c40")
    sheet.save(a.output/"field_junction.png",optimize=True)
    print(group,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("upload","log","clips","annotations","output"):p.add_argument(k,type=Path)
    run(p.parse_args())
