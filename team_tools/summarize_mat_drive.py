"""Aggregate matched closed-loop trajectories, recorded-frame replay and Jetson bench evidence."""
import argparse
import json
from pathlib import Path

if __package__:
    from .report_fonts import malgun
else:
    from report_fonts import malgun
from zipfile import ZipFile
from io import BytesIO
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from field_recordings import development_run_id, load,save,sha,timing,records
from field_trials import MatCamera,common_error
from evaluate_mat_drive import real_log
from image_follow_data import PRIOR


def read_runs(folder,kind="lap"):
    return [load(p) for p in sorted(folder.glob(kind+"_*.json"))]


def stats(rows):
    return dict(runs=len(rows),laps=sum(r["lap"] for r in rows),wrong=sum(r["wrong_branch_entries"] for r in rows),
                stops=sum(r["visible_stops"] for r in rows),minimum_coverage=min(r["coverage"] for r in rows),
                median_completion_s=float(np.median([r["samples"][-1][0] for r in rows if r["lap"]])) if any(r["lap"] for r in rows) else None,
                peak_requested_pwm=max((max(r["observed_command_max"]) for r in rows if "observed_command_max" in r),default=None))


def paired(a,b):
    a=sorted(a,key=lambda r:r["trial"])
    b=sorted(b,key=lambda r:r["trial"])
    assert len(a)==len(b) and all(x["trial"]==y["trial"] and x["first_rgb"]==y["first_rgb"] for x,y in zip(a,b))
    return common_error([group for r in a for group in r["bins"]],[group for r in b for group in r["bins"]])


def trajectory_plot(layout,old,new,path,caption):
    fontpath=malgun()
    def font(size):return ImageFont.truetype(str(fontpath),size) if fontpath.is_file() else ImageFont.load_default()
    canvas=Image.new("RGB",(1272,855),"white");draw=ImageDraw.Draw(canvas)
    draw.text((30,12),"최초 매트  ·  가상 차체 중심 궤적   |   "+caption,font=font(25),fill="#172b31")
    draw.text((30,57),"검은 띠 중앙",font=font(16),fill="#596569")
    draw.text((185,57),"주황  기존 조향",font=font(16),fill="#b24d20")
    draw.text((365,57),"청록  개선 조향",font=font(16),fill="#007975")
    draw.text((545,57),"점  출발 위치       화살표  출발 방향",font=font(16),fill="#34494c")
    byold={r["trial"]:r for r in old};bynew={r["trial"]:r for r in new}
    for j,direction in enumerate(("fwd","rev")):
        for i in range(3):
            name="lap_%d_%s"%(i,direction);a,b=byold[name],bynew[name]
            x0,y0=16+418*i,97+375*j
            draw.rounded_rectangle((x0,y0,x0+404,y0+360),radius=12,outline="#d1dbda")
            draw.text((x0+13,y0+6),"출발 %d   %s"%(i+1,"정방향" if j==0 else "역방향"),font=font(17),fill="#243b40")
            side=layout["map_side_m"]*1.02
            def uv(p):return (x0+202+319*p[0]/side,y0+180-319*p[1]/side)
            outer=layout["outer_points"]
            draw.line([uv(p) for p in outer+[outer[0]]],fill="#929b99",width=7)
            for line in layout["branches"]:
                draw.line([uv(p) for p in line],fill="#cec9c0",width=3)
            for r,color,w in ((a,"#c26b31",4),(b,"#007b7b",2)):
                draw.line([uv(s[1:3]) for s in r["samples"]],fill=color,width=w)
            sx,sy=uv(b["samples"][0][1:3]);ang=b["samples"][0][3]
            dx,dy=np.cos(ang),-np.sin(ang)
            draw.ellipse((sx-4,sy-4,sx+4,sy+4),fill="#263a40")
            ex,ey=sx+18*dx,sy+18*dy
            draw.line((sx,sy,ex,ey),fill="#263a40",width=3)
            draw.polygon([(ex,ey),(ex-7*dx-4*dy,ey-7*dy+4*dx),(ex-7*dx+4*dy,ey-7*dy-4*dx)],fill="#263a40")
            draw.text((x0+13,y0+328),"통과율  %.1f%% → %.1f%%     S 오진입  %d → %d"%(100*a["coverage"],100*b["coverage"],a["wrong_branch_entries"],b["wrong_branch_entries"]),font=font(14),fill="#345155")
    canvas.save(path)


def real_corner_plot(out, dest):
    log=real_log();head=records(log)[0]
    old=load(out/"replay/released.json")["frames"]
    new=load(out/"replay/steering.json")["frames"]
    img=Image.new("RGB",(1100,505),"white")
    d=ImageDraw.Draw(img)
    path=malgun()
    def font(n):return ImageFont.truetype(str(path),n) if path.is_file() else ImageFont.load_default()
    d.text((22,12),"실차 원본 영상에서 재생한 조향",font=font(25),fill="#17363c")
    d.text((24,54),"위쪽은 좌회전, 아래쪽은 우회전입니다. 주황은 당시 모터 명령, 청록은 같은 영상에서 계산한 후보 명령입니다.",font=font(15),fill="#42545a")
    with ZipFile(log.parent/head["clip_file"]) as clips:
        for row,(lo,hi,example,title) in enumerate(((665,687,677,"초록 코너"),(811,836,827,"보라 코너"))):
            top=100+190*row
            photo=Image.open(BytesIO(clips.read("frames/%08d.png"%example))).convert("RGB").resize((160,160))
            img.paste(photo,(24,top))
            d.text((199,top),title+"  ·  원본 "+str(example)+"번",font=font(17),fill="#273e41")
            ax0,ax1=275,1065
            mid=top+96
            d.line((ax0,mid,ax1,mid),fill="#bcc6c6",width=1)
            for value,label in ((.39,"좌"),(-.39,"우")):
                d.text((239,mid-value*135-10),label,font=font(14),fill="#616d6d")
            for series,col,width in ((old,"#c06d36",4),(new,"#087f80",3)):
                points=[]
                for n in range(lo,hi+1):
                    a,b=series[n-1]["pwm"]
                    points.append((ax0+(n-lo)*(ax1-ax0)/(hi-lo),mid-(b-a)*135))
                d.line(points,fill=col,width=width)
            d.text((ax0,top+153),str(lo),font=font(13),fill="#536668")
            d.text((ax1-30,top+153),str(hi),font=font(13),fill="#536668")
    img.save(dest/"recorded_corners.png")


def summarize(out,dest):
    dest.mkdir(parents=True,exist_ok=True)
    layout=MatCamera(load(PRIOR)).layout
    real_corner_plot(out,dest)
    metrics={};centers={}
    for split in ("nominal","holdout","independent","confirmation"):
        split_folder = out/"simulation"/split
        if not split_folder.is_dir():
            continue
        for cond in sorted(split_folder.iterdir()):
            groups={}
            for sub in sorted(cond.iterdir()):
                sample=read_runs(sub)
                if len(sample)==6:groups[sub.name]=sample
            tag=split+"/"+cond.name
            metrics[tag]={n:stats(d) for n,d in groups.items()}
            if "released" in groups and "steering" in groups:
                centers[tag]=paired(groups["released"],groups["steering"])
                if tag=="independent/nominal":
                    trajectory_plot(layout,groups["released"],groups["steering"],dest/"trajectories_as_shipped.png","기존 상한 0.39 · 개선 상한 0.40")
                    if "released_matched" in groups:
                        trajectory_plot(layout,groups["released_matched"],groups["steering"],dest/"trajectories.png","양쪽 PWM 상한 0.40")
    rep={f.stem:load(f)["summary"] for f in sorted((out/"replay").glob("*.json"))}
    audit=load(out/"independent_audit.json")["candidates"]
    merge=read_runs(out/"simulation/nominal/nominal/steering","merge")
    with ZipFile(out/"device/steering.zip") as archive:
        spec=json.loads(archive.read("JETANK_Drive/drive.json"))
    rows=records(real_log())
    frames,acks,pairs=timing(rows)
    historic={key:np.percentile([r[key] for r in frames],[50,95,99]).tolist() for key in ("predict_ms","frame_age_ms")}
    historic["lease_expired"]=sum(r.get("reason")=="lease_expired" for r in rows)
    historic["duration_s"]=frames[-1]["capture_mono_s"]-frames[0]["capture_mono_s"]
    regular=[metrics[t]["steering"] for t in ("nominal/nominal","independent/nominal")]
    scored = [r for split in ("nominal", "independent") for r in read_runs(out/"simulation"/split/"nominal"/"steering")] + merge
    if len(scored) != 18 or any(r.get("controller_sha256") != spec["controller_sha256"] or
                                r["model_sha256"] != spec["model_sha256"] or r["pwm"] != .40 for r in scored):
        raise ValueError("Repeat the 12 lap and six merge runs against the frozen deployment ZIP")
    decision=dict(model_sha256=spec["model_sha256"],controller_sha256=spec["controller_sha256"],pwm=.40,physical=False,
                  all_laps=all(r["runs"]==r["laps"]==6 and r["wrong"]==0 for r in regular),
                  all_rejoined_by_next_corner=len(merge)==6 and all(r["merge_pass"] for r in merge),
                  development_run_ids=[rep["released"]["run_id"],
                                       development_run_id("02_edge_corner_smooth", .75)])
    save(dest/"simulation_acceptance.json",decision)
    benches={}
    board=out/"device"
    for name in ("steering","student","ensemble","steering_soak"):
        f=board/("bench_"+name+".json")
        if f.is_file():
            measured=load(f)
            with ZipFile(board/(name.split("_")[0]+".zip")) as z:
                identity=json.loads(z.read("JETANK_Drive/drive.json"))
            if measured["model"]==identity["model_sha256"] and measured["controller"]==identity["controller_sha256"]:
                benches[name]=measured
    equal={}
    for split in ("nominal","independent"):
        folder=out/"equal_pwm_039/simulation"/split/"nominal"
        old,new=[read_runs(folder/n) for n in ("released","steering")]
        if len(old)==len(new)==6:
            equal[split]=dict(old=stats(old),new=stats(new),common=paired(old,new))
    matched={}
    for split in ("nominal","independent"):
        folder=out/"simulation"/split/"nominal"
        old,new=[read_runs(folder/n) for n in ("released_matched","steering")]
        if len(old)==len(new)==6:
            matched[split]=dict(old=stats(old),new=stats(new),common=paired(old,new))
    board_gates={}
    for name,measured in benches.items():
        cycle=measured["cycles"]
        regular=sum(row["normal_input_processing_expiries"] for row in cycle)
        full=(len(cycle)==1 and cycle[0]["active_s"]>=900 if name.endswith("soak") else len(cycle)==3 and all(row["frames"]==1444 for row in cycle))
        saved=all(row["recording_complete"] and row["acknowledged_frames"]==row["frames"] for row in cycle)
        frontend=measured.get("widget_updates_received",0)>0
        board_gates[name]=dict(full=full,complete_recording=saved,widget_received=frontend,normal_input_expiries=regular,
                              all_expiries=sum(row["expires"] for row in cycle),deadline_late_frames=sum(row["late_frames"] for row in cycle),
                              timing_pass=bool(full and saved and frontend and regular==0))
    if "ensemble" in benches and "steering" in benches:
        e,a=[np.asarray(benches[k]["pooled_ms"]["capture_to_send"]) for k in ("ensemble","steering")]
        delta=e-a
        board_gates["ensemble"].update(delta_p95_ms=float(delta[1]),delta_p99_ms=float(delta[2]),
                 latency_increase_within_limit=bool(delta[1]<=5 and delta[2]<=10))
    incidents=load(out/"incident_trials.json")
    for trial in incidents["trials"]:trial.pop("trace",None)
    result=dict(simulation=metrics,matched_centers=centers,regression=rep,static_audit=audit,simulation_gate=decision,
                real_incident_simulation=incidents,archived_device_timing=historic,model_training=load(out/"training.json"),
                physical_laps=None,verified_pwm=spec["verified_pwm"],equal_pwm_039=equal,matched_pwm_040=matched,device_gates=board_gates,package_sha256=sha(out/"device/steering.zip"),bench=benches)
    for file, field in (("confirmation_start.json", "extra_start_diagnostic"),
                        ("straight_output.json", "straight_virtual_pwm"),
                        ("field_commands_detail.json", "archived_corner_commands"),
                        ("board_clock/summary.json", "measured_board_clocks"),
                        ("straight_dev_study/summary.json", "straight_steering_ablation"),
                        ("verification_status.json", "verification_status")):
        if (out/file).is_file():
            result[field] = load(out/file)
    before_idle = out/"before_idle"
    if (before_idle/"diagnostic_summary.json").is_file():
        result["before_idle_collection"] = dict(
            official=load(before_idle/"bench_steering_soak.json"),
            diagnostic=load(before_idle/"diagnostic_summary.json"),
            original_cycles=load(before_idle/"bench_steering.json")["pooled_ms"],
            original_ensemble_cycles=load(before_idle/"bench_ensemble.json")["pooled_ms"])
    if (out/"idle_simulation_equivalence.json").is_file():
        result["same_driving_policy_simulation"] = load(out/"idle_simulation_equivalence.json")
    if "measured_board_clocks" in result:
        first = out/"board_clock/clock_1"
        a, b = (read_runs(first/name) for name in ("released_matched", "steering"))
        if len(a) == len(b) == 6:
            trajectory_plot(layout,a,b,dest/"trajectories_board.png","장비 지연 첫 반복 · 양쪽 PWM 0.40")
    if (out/"package_smoke.json").exists():result["desktop_package_test"]=load(out/"package_smoke.json")
    if (out/"policy_equivalence.json").is_file():result["optical_equivalence"]=load(out/"policy_equivalence.json")
    for source,field in (("device_widget_smoke.json","notebook_controls"),
                         ("device_paced_smoke.json","paced_notebook_controls"),
                         ("prepare_result.json","host_engine")):
        if (board/source).is_file():
            measurement = load(board/source)
            if measurement.get("controller_sha256") == spec["controller_sha256"]:
                if field == "paced_notebook_controls" and (
                        measurement.get("zip_sha256") != result["package_sha256"]
                        or measurement.get("fixture_fps") != 21
                        or measurement.get("motor") != "memory-only pipe"):
                    raise ValueError("The paced notebook result needs the release ZIP and motor-isolated 21 Hz input")
                result[field] = measurement
            elif field == "host_engine":
                result["preliminary_host_engine"] = measurement
            else:
                raise ValueError("The UI smoke test is for a different runtime")
    field_candidate = {"name": "steering", "status": "field_trial_candidate", "independent_physical_runs": 0,
                       "independent_physical_pass": None, "verified_highest_pwm": spec["verified_pwm"]}
    field_candidate["three_replay_timing_pass"] = board_gates.get("steering", {}).get("timing_pass")
    field_candidate["device_timing_pass"] = None
    if "steering" in board_gates and "steering_soak" in board_gates:
        field_candidate["device_timing_pass"] = all(board_gates[name]["timing_pass"] for name in ("steering", "steering_soak"))
    result["candidate_status"] = field_candidate
    save(dest/"results.json",result)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("out",type=Path);p.add_argument("dest",type=Path)
    args=p.parse_args();summarize(args.out,args.dest)
