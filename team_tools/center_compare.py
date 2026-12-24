"""Compare registered closed-loop chassis trajectories on the same printed route."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

if __package__:
    from .report_fonts import malgun
else:
    from report_fonts import malgun
from zipfile import ZipFile
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT=Path(__file__).resolve().parents[1]


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def trace(text):
    return [json.loads(line) for line in text.splitlines()]


def route_errors(rows):
    bins=defaultdict(list)
    for row in rows:
        bins[row["route_bin"]].append(1000*row["cross_track_error_m"])
    return {i:float(np.median(v)) for i,v in bins.items()}


def matched(a,b):
    shared=sorted(a.keys() & b.keys())
    if not shared:
        return {"bins":0,"first":None,"second":None}
    sample=lambda z:[float(np.mean([z[i] for i in shared])),float(np.percentile([z[i] for i in shared],95))]
    return {"bins":len(shared),"first":sample(a),"second":sample(b)}


def by_section(rows,route,reverse):
    points=np.array(route)
    mid=(points+np.roll(points,-1,axis=0))*.5
    length=np.linalg.norm(np.roll(points,-1,axis=0)-points,axis=1)
    s=np.r_[0.,np.cumsum(length)[:-1]]+length/2
    # Four corner centres in the four quadrants, selected by distance from the mat centre.
    origin=(points.min(axis=0)+points.max(axis=0))/2
    rel=mid-origin
    apex=[]
    for a,b in ((1,1),(-1,1),(-1,-1),(1,-1)):
        ids=np.flatnonzero((rel[:,0]*a>0)&(rel[:,1]*b>0))
        apex.append(s[ids[np.argmax(np.linalg.norm(rel[ids],axis=1))]])
    total=sum(length)
    grouped=defaultdict(list)
    for r in rows:
        pos=(r["route_bin"]+.5)*total/512
        offsets=(pos-np.array(apex)+total/2)%total-total/2
        delta=offsets[np.argmin(abs(offsets))]*(-1 if reverse else 1)
        label="straight" if abs(delta)>.14 else "apex" if abs(delta)<=.035 else "entry" if delta<0 else "exit"
        xy=np.array([r["pose"]["x"],r["pose"]["y"]])
        i=np.searchsorted(np.cumsum(length),pos,side="right")%len(points)
        d=np.roll(points,-1,axis=0)[i]-points[i]
        # Choose the perpendicular pointing into the mat interior.
        n=np.array([-d[1],d[0]])/max(length[i],1e-10)
        if n@(origin-mid[i])<0:n=-n
        grouped[label].append([r["cross_track_error_m"]*1000,float((xy-mid[i])@n)*1000])
    return {k:{"frames":len(v),"mean_mm":float(np.mean(np.array(v)[:,0])),"p95_mm":float(np.percentile(np.array(v)[:,0],95)),"signed_inward_mean_mm":float(np.mean(np.array(v)[:,1]))} for k,v in grouped.items()}


def score(s):
    return dict(passed=s["success"],coverage_pct=100*s["route_coverage_fraction"],
                progress_m=s["net_progress_m"],lap_s=s["simulated_seconds"] if s["success"] else None,
                duration_s=s["simulated_seconds"],center_mean_mm=1000*s["mean_cross_track_error_m"],
                center_p95_mm=1000*s["center_p95_m"],termination=s["termination"],stops=s["stop_and_action_reasons"])


def font(size,bold=False):
    for name in (str(malgun(bold)),"DejaVuSans.ttf"):
        try:return ImageFont.truetype(name,size)
        except OSError:pass
    return ImageFont.load_default()


def draw_maps(entries,group,label,file):
    size=520;pad=26;top=110;row_h=size+67
    side=read(ROOT/"virtual_track/config.json")["track"]["map_side_m"]
    original=Image.open(ROOT/"virtual_track/assets/mat_albedo.png").convert("RGB").resize((size,size),Image.Resampling.LANCZOS)
    bg=Image.blend(original,Image.new("RGB",(size,size),"#ffffff"),.68)
    img=Image.new("RGB",(3*(size+pad)+pad,top+2*row_h+8),"#fcfcfa")
    pen=ImageDraw.Draw(img)
    pen.text((pad,8),"최초 매트  |  시뮬레이션에서 기록한 차체 중심 궤적",font=font(31,True),fill="#15272f")
    pen.text((pad,56),"점선  지정 외곽 경로      주황  기존 조향      청록  "+label+"      ○  출발      ▲  종료",font=font(21),fill="#233943")
    def pixel(x,y):
        return ((x/side+.5)*size,(.5-y/side)*size)
    for k,(s,tracks,scores) in entries.items():
        tile=bg.copy();d=ImageDraw.Draw(tile)
        ref=[pixel(*p[:2]) for p in s["route"]]
        for i,(a,b) in enumerate(zip(ref,ref[1:]+ref[:1])):
            if i%2==0:d.line([a,b],fill="#373c42",width=2)
        for which,color in [("smooth","#d35715"),(group,"#007a84")]:
            pts=[pixel(r["pose"]["x"],r["pose"]["y"]) for r in tracks[which]]
            d.line(pts,fill=color,width=5)
            x,y=pts[-1];d.polygon([(x,y-8),(x-7,y+6),(x+7,y+6)],fill=color,outline="white",width=2)
        x,y=pixel(s["pose"]["x"],s["pose"]["y"])
        d.ellipse((x-7,y-7,x+7,y+7),fill="white",outline="#17252a",width=3)
        col=s["start"];row=int(s["reverse"]);x=pad+col*(size+pad);y=top+row*row_h
        img.paste(tile,(x,y))
        dr="역방향" if row else "정방향"
        pen.text((x+2,y+size+5),f"출발 {col+1}  {dr}    |    경로 통과율   {scores['smooth']['coverage_pct']:.1f}%  →  {scores[group]['coverage_pct']:.1f}%",font=font(20),fill="#1c323c")
    img.save(file,optimize=True)


def main(a):
    groups=["smooth","ground","centered","retrained"]+a.extra
    a.out.mkdir(parents=True,exist_ok=True)
    pairs={};plots={}
    with ZipFile(a.archive) as old:
        for refpath in sorted((a.drive/"smooth").glob("normal*/summary.json")):
            name=refpath.parent.name
            ref=read(refpath);common={k:ref[k] for k in ("pose","route","seed","optics","threshold","frequency_hz","fixed_pwm","development","condition")}
            assert not ref["development"] and ref["fixed_pwm"]==.39
            tracks={};scores={};sections={};bins={}
            refhash=hashlib.sha256((refpath.parent/"start.jpg").read_bytes()).hexdigest()
            for k in groups:
                folder=a.drive/k/name;s=read(folder/"summary.json")
                assert all(s[key]==value for key,value in common.items()) and not s["oracle"]
                assert hashlib.sha256((folder/"start.jpg").read_bytes()).hexdigest()==refhash
                tracks[k]=trace((folder/"trajectory.jsonl").read_text(encoding="utf8"))
                scores[k]=score(s);bins[k]=route_errors(tracks[k])
                sections[k]=by_section(tracks[k],s["route"],s["reverse"])
            orig=trace(old.read("drive/round3/"+name+"/trajectory.jsonl"))
            baseline=json.loads(old.read("drive/round4/"+name+"/summary.json"))
            assert abs(ref["mean_cross_track_error_m"]-baseline["mean_cross_track_error_m"])<1e-9
            assert ref["route_coverage_fraction"]==baseline["route_coverage_fraction"]
            oracle=read(a.oracle/name/"summary.json")
            assert oracle["pose"]==ref["pose"] and oracle["route"]==ref["route"]
            scores["ideal"]=score(oracle)
            pairs[name]=dict(start=ref["start"],reverse=ref["reverse"],seed=ref["seed"],start_sha256=refhash,
                metrics=scores,sections=sections,relative_to_smooth={k:matched(bins["smooth"],bins[k]) for k in groups[1:]},
                relative_to_round3={k:matched(route_errors(orig),bins[k]) for k in groups})
            plots[name]=(ref,tracks,scores)
    assert len(pairs)==6
    stats={}
    for k in groups+["ideal"]:
        vals=[p["metrics"][k] for p in pairs.values()]
        stats[k]=dict(laps=sum(v["passed"] for v in vals),mean_coverage_pct=float(np.mean([v["coverage_pct"] for v in vals])),
                      center_mean_mm=float(np.mean([v["center_mean_mm"] for v in vals])),
                      mean_trial_p95_mm=float(np.mean([v["center_p95_mm"] for v in vals])),
                      worst_trial_p95_mm=max(v["center_p95_mm"] for v in vals),
                      center_gates_met=sum(v["passed"] and v["center_mean_mm"]<=10 and v["center_p95_mm"]<=20 for v in vals),
                      lap_s=[v["lap_s"] for v in vals if v["passed"]])
    for k in groups[1:]:
        both=[p["relative_to_smooth"][k] for p in pairs.values() if p["relative_to_smooth"][k]["bins"]]
        stats[k]["matched"]={side:np.mean([r[side] for r in both],axis=0).tolist() for side in ("first","second")}
        stats[k]["shared_bins_by_trial"]=[r["bins"] for r in both]
    labels={"ground":"현재 프레임 지면 좌표","centered":"4차 · 차체 중심 조향","retrained":"480장 보강 · 차체 중심 조향"}
    for k in groups[1:]:
        draw_maps(plots,k,labels.get(k,"코너 조기 조향"),a.out/(k+"_trajectories.png"))
    (a.out/"comparison.json").write_text(json.dumps(dict(trials=pairs,aggregate=stats),indent=1),encoding="utf8")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("drive","oracle","archive","out"):p.add_argument(arg,type=Path)
    p.add_argument("--extra",nargs="*",default=[])
    main(p.parse_args())
