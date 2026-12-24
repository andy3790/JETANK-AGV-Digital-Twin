"""Score matched physical route bins, annotate original-mat trajectories and audit failure frames."""
import argparse
from collections import defaultdict,Counter
import hashlib
import json
from pathlib import Path

if __package__:
    from .report_fonts import malgun
else:
    from report_fonts import malgun
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from round4_failure import classify
from round4_data import ROOT

def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def bins(trace):
    results=defaultdict(list)
    for row in trace:
        results[row["route_bin"]].append(row["cross_track_error_m"]*1000)
    return results


def matched(aa,bb):
    a,b=bins(aa),bins(bb)
    common=sorted(a.keys()&b.keys())
    # One median per physical route bin. A stationary frame sequence gets no extra weight.
    summarize=lambda d:[float(np.mean([np.median(d[j]) for j in common])),
                        float(np.percentile([np.median(d[j]) for j in common],95))]
    return dict(common_bins=len(common),round3=summarize(a),round4=summarize(b),keys=common)


def font(sz):
    for f in (str(malgun()),"DejaVuSans.ttf"):
        try:return ImageFont.truetype(f,sz)
        except OSError:pass
    return ImageFont.load_default()


def maps(entries,out):
    original=Image.open(ROOT/"virtual_track/assets/mat_albedo.png").convert("RGB")
    side=json.loads((ROOT/"virtual_track/config.json").read_text())["track"]["map_side_m"]
    size=420
    bg=Image.blend(original.resize((size,size),Image.Resampling.LANCZOS),Image.new("RGB",(size,size),"white"),.66)
    xy=lambda x,y:((x/side+.5)*size,(.5-y/side)*size)
    ts=Image.new("RGB",(3*(size+18)+18,2*(size+61)+72),"#fbfaf6");dr=ImageDraw.Draw(ts)
    dr.text((20,10),"최초 매트  |  정·역방향 차체 중심 궤적",font=font(24),fill="#172c32")
    dr.text((20,49),"검정 점선은 외곽 경로  ·  주황은 3차  ·  청록은 4차  ·  원은 출발, 삼각형은 최종 위치",font=font(16),fill="#26383d")
    for name,meta,three,four in entries:
        canvas=bg.copy();draw=ImageDraw.Draw(canvas)
        path=[xy(*p[:2]) for p in meta["route"]]
        for j,(a,b) in enumerate(zip(path,path[1:]+path[:1])):
            if j%2==0:draw.line([a,b],fill="#282f38",width=2)
        for trace,col,width in [(four,"#037b7c",4),(three,"#d45021",3)]:
            points=[xy(r["pose"]["x"],r["pose"]["y"]) for r in trace]
            draw.line(points,fill=col,width=width)
            x,y=points[-1];draw.polygon([(x,y-6),(x-5,y+4),(x+5,y+4)],fill=col,outline="white")
        sx,sy=xy(meta["pose"]["x"],meta["pose"]["y"])
        draw.ellipse((sx-5,sy-5,sx+5,sy+5),fill="white",outline="#172c32",width=2)
        col=meta["start"];row=int(meta["reverse"])
        x=18+col*(size+18);y=82+row*(size+54)
        ts.paste(canvas,(x,y))
        dr.text((x+2,y+size+4),f"출발 {col+1}  |  "+("역방향" if row else "정방향"),font=font(17),fill="#172c32")
    ts.save(out/"original_mat_trajectories.png")


def summarize_dir(root,out):
    pairs={};maps_in=[];failed={}
    for f in sorted((root/"round4").glob("*/summary.json")):
        name=f.parent.name
        ss=[read(root/model/name/"summary.json") for model in ("round3","round4")]
        traces=[[json.loads(line) for line in (root/model/name/"trajectory.jsonl").read_text(encoding="utf8").splitlines()]
                for model in ("round3","round4")]
        assert ss[0]["pose"]==ss[1]["pose"] and ss[0]["optics"]==ss[1]["optics"]
        assert ss[0]["seed"]==ss[1]["seed"] and ss[0]["route"]==ss[1]["route"]
        for s in ss:
            assert not s["oracle"] and s["controller"]=="FieldController(smooth)" and s["fixed_pwm"]==.39
        start_hash=[hashlib.sha256((root/k/name/"start.jpg").read_bytes()).hexdigest() for k in ("round3","round4")]
        assert start_hash[0]==start_hash[1],(name,"initial RGB differs")
        rec=dict(start_jpeg_sha256=start_hash[0],condition=ss[0]["condition"],slot=ss[0]["start"],reverse=ss[0]["reverse"],
                 matched_center_mm=matched(*traces),models={})
        for k,s in zip(("round3","round4"),ss):
            rec["models"][k]={key:s[key] for key in ("termination","success","completion_fraction","route_coverage_fraction",
                "route_length_m","net_progress_m","simulated_seconds","mean_cross_track_error_m","center_p95_m","stop_and_action_reasons")}
        pairs[name]=rec
        if ss[0]["condition"]=="normal":
            maps_in.append((name,ss[1],*traces))
            for model,s in zip(("round3","round4"),ss):
                if not s["success"]:
                    failed[model+"/"+name]=[classify(item,root/model/name) for item in s["failure_audit"]]
    assert len(pairs)==36 and len(maps_in)==6
    maps(maps_in,out)
    totals={}
    for cond in sorted({r["condition"] for r in pairs.values()}):
        rows=[r for r in pairs.values() if r["condition"]==cond]
        totals[cond]={}
        for tag in ("round3","round4"):
            m=[r["models"][tag] for r in rows]
            totals[cond][tag]=dict(laps=sum(q["success"] for q in m),attempts=len(m),
                mean_coverage=float(np.mean([q["route_coverage_fraction"] for q in m])),
                min_coverage=min(q["route_coverage_fraction"] for q in m),max_coverage=max(q["route_coverage_fraction"] for q in m),
                mean_completion=float(np.mean([q["completion_fraction"] for q in m])),
                center_mean_mm=float(np.mean([q["mean_cross_track_error_m"] for q in m]))*1000,
                mean_trial_p95_mm=float(np.mean([q["center_p95_m"] for q in m]))*1000,
                paired_bin_mean_mm=float(np.mean([r["matched_center_mm"][tag][0] for r in rows])),
                paired_bin_p95_mm=float(np.mean([r["matched_center_mm"][tag][1] for r in rows])),
                terminations=dict(Counter(q["termination"] for q in m)))
    return dict(trials=pairs,by_condition=totals,failure_frames=failed)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
    (a.out/"paired_drive.json").write_text(json.dumps(summarize_dir(a.root,a.out),indent=1))
