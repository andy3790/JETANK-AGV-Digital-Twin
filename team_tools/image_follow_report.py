"""Publish original-mat comparison figures and a compact field release report."""
import argparse
from pathlib import Path

if __package__:
    from .report_fonts import malgun
else:
    from report_fonts import malgun
from collections import Counter
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from image_follow_data import OUTPUT, PRIOR, HOME, YELLOW, ROOT
from field_twin import MatCamera
from field_recordings import load,save,sha,records,clip_frames


def font(n,bold=False):
    path=malgun(bold)
    return ImageFont.truetype(str(path),n) if path.is_file() else ImageFont.truetype("DejaVuSans.ttf",n)


def trajectories(twin,folder,kind,out):
    table=load(folder/"nominal/trials.json")["runs"]
    page=Image.new("RGB",(1092,846),"#f9f8f4")
    d=ImageDraw.Draw(page)
    d.text((26,12),"최초 매트 한 바퀴" if kind=="lap" else "노란 S자에서 외곽선 합류",font=font(27,True),fill="#132b39")
    d.text((27,52),"PWM 0.39   ·   보정된 색·밝기와 실차 기록 지연을 적용한 시뮬레이션",font=font(15),fill="#455963")
    for x,col,label in ((32,"#d05c28","기존 조향"),(206,"#00767a","새 자동 주행")):
        d.line((x,93,x+36,93),fill=col,width=5)
        d.text((x+47,81),label,font=font(16,True),fill=col)
    d.text((421,82),"●  출발점       ×  미완주 정지점",font=font(15),fill="#394e56")
    scale=318
    tex=Image.fromarray(twin.texture).resize((scale,scale),Image.Resampling.LANCZOS)
    tex=Image.blend(tex,Image.new("RGB",tex.size,"#ffffff"),.67)
    side=twin.p["mat_side_m"]
    for r,dr in enumerate(("fwd","rev")):
        for i in range(3):
            title="%s_%d_%s"%(kind,i,dr)
            rows={q["version"]:q for q in table if q["trial"]==title}
            x,y=26+362*i,118+r*360
            d.text((x,y),"%d번 출발 · %s"%(i+1,"정방향" if dr=="fwd" else "역방향"),font=font(16,True),fill="#203948")
            gx,gy=x,y+29
            page.paste(tex,(gx,gy))
            def positions(samples):
                return [(round(gx+(v[1]/side+.5)*(scale-1)),round(gy+(.5-v[2]/side)*(scale-1))) for v in samples]
            for key,col,width in (("auto","#00767a",4),("previous","#d05c28",2)):
                row=rows[key]
                pts=positions(row["samples"])
                d.line(pts,fill=col,width=width)
                if not row["lap" if kind=="lap" else "merge_pass"]:
                    xx,yy=pts[-1]
                    for s in (-1,1):
                        d.line((xx-4,yy-4*s,xx+4,yy+4*s),fill=col,width=2)
            xx,yy=positions(rows["auto"]["samples"])[0]
            d.ellipse((xx-4,yy-4,xx+4,yy+4),fill="#152b39",outline="white",width=1)
    page.save(out)


def incident_figure(data,out):
    marked={r["frame"]:r for r in data["frames"]}
    ids=[607,625,650,670,697]
    base=HOME/"Road_Head_Lab/logs"
    for p in base.glob("drive_*.jsonl*"):
        rec=records(p)
        if rec[0]["run_id"]==data["run_id"]:
            break
    frames={r["frame"]:r for r in rec if r["kind"]=="frame"}
    found=dict((n,rgb) for n,rgb in clip_frames(base/rec[0]["clip_file"],data["run_id"],frames) if n in ids)
    page=Image.new("RGB",(5*227,300),"#faf9f5")
    d=ImageDraw.Draw(page)
    d.text((9,4),"실차 영상 재생   ·   초록 선분은 판독한 외곽선 폭, 주황은 기록된 근점, 청록은 새 근점",font=font(17,True),fill="#253a40")
    for i,n in enumerate(ids):
        x=i*227
        page.paste(Image.fromarray(found[n]),(x,35))
        d.text((x+6,263),str(n)+"번 프레임",font=font(16),fill="#263a40")
        row=marked[n]
        lo,hi=row["interval"]
        y=235
        d.line((x+lo,y+6,x+hi,y+6),fill="#9efa57",width=4)
        for xx,col in ((row["recorded_x"],"#ff6c28"),(row["candidate_x"],"#14cbbf")):
            if xx is not None:
                d.ellipse((x+xx-4,y-4,x+xx+4,y+4),fill=col,outline="#14242b")
    page.save(out)


def make(root,candidate,kit):
    audit=root/"evaluation"
    sim=root/"simulation"
    twin=MatCamera(load(PRIOR))
    for key in ("lap","merge"):
        trajectories(twin,sim,key,root/(key+"_comparison.png"))
    incident=load(audit/"historical_incident.json")
    incident_figure(incident,root/"real_replay.png")
    scores={k:load(sim/k/"summary.json")["scores"] for k in ("nominal","left_weak","right_weak")}
    metrics=next(iter(load(audit/"perception.json").values()))
    fixed=load(audit/"fixed_218.json")
    reps=load(audit/"replacement.json")
    data=load(root/"dataset/dataset.json")
    spec=load(candidate/"auto_candidate.json")
    rows=incident["frames"]
    old_inside=sum(r["interval"][0]-.5<=r["recorded_x"]<=r["interval"][1]+.5 for r in rows)
    old_off=[r for r in rows if not any(r["recorded_pwm"])]
    now_moving=sum(bool(r["candidate_pwm"] and any(r["candidate_pwm"])) for r in old_off)
    paired=load(sim/"nominal/trials.json")
    extra=load(root/"independent_starts/nominal/summary.json")["scores"]
    strict=scores["nominal"]
    passage=paired["common_center_error"]
    match=[v for k,v in passage.items() if k.startswith("lap") and v["baseline"] and v["candidate"]]
    std={key:{m:float(np.mean([row[key][m] for row in match])) for m in ("mean_mm","p95_mm")} for key in ("baseline","candidate")}
    gap=[r for r in paired["runs"] if r.get("blind_control_frames_moving") is not None and r["version"]=="auto"]
    artifacts={f.name:sha(f) for f in (kit,candidate/"road_following_auto.pt",candidate/"auto_track.onnx",candidate/"mask_reference.npz",root/"dataset/dataset.json")}
    fresh=load(root/"release_print/audit.json")
    seam=load(audit/"seam_regression.json")
    extra_print=load(audit/"extra_print.json")
    photo=load(PRIOR.with_name("appearance_comparison.json"))
    heldout=next(view for view in photo["views"] if view["role"]=="appearance_holdout")
    save(audit/"camera_comparison.json",dict(photo,profile_sha256=sha(PRIOR)))
    replay=load(audit/"print_regression.json")
    package=load(root/"package_check.json")
    if package["package_sha256"]!=sha(kit) or spec["controller_sha256"]!=sha(ROOT/"team_tools/jetson_upload/image_follow.py"):
        raise ValueError("Package or controller was changed after verification")
    for folder in (sim,root/"independent_starts"):
        for f in folder.glob("*_auto_*.json"):
            row=load(f)
            if (row["image_steering"]!=spec["image_steering"] or row["controller_sha256"]!=spec["controller_sha256"]
                    or row["model_sha256"]!=spec["sha256"]["auto_track.onnx"]):
                raise ValueError("Different model or controller in " + str(f))
    evidence=dict(model=spec["sha256"]["auto_track.onnx"],model_sha256=spec["sha256"]["auto_track.onnx"],
        controller_sha256=spec["controller_sha256"],all_laps=strict["auto"]["clean_laps"]==6,
        all_merges=strict["auto"]["strict_merges"]==6,all_rejoined_by_next_corner=strict["auto"]["merges"]==6,pwm=.39,source_counts=dict(Counter(r["source"] for r in data["rows"])),
        split_counts=dict(Counter(r["split"] for r in data["rows"])),software=load(root/"package_check.json"),simulation=scores,center_common=std,
        independent_print={k:fresh[k] for k in ("seed","samples","false_starts","visible_started")},purple_regression=replay,seam_regression=seam,extra_print=extra_print,appearance=photo,
        extra_starts=extra,comparable_starts=len(match),historical_incident=dict(run_id=incident["run_id"],recorded_controller=incident["recorded_controller"],replayed_frames=incident["replayed_frames"],total=len(rows),old_inside=old_inside,new_inside=incident["on_reviewed_ink"],old_stopped=len(old_off),new_commands_on_old_stops=now_moving),
        replacement=dict(false_start=sum(r["false_start"] for r in reps),first_zero=sum(r["first_loss_zero"] for r in reps),
                        starts=sum(r["started"] for r in reps),restarts=sum(r["replaced_within_s"] is not None and r["replaced_within_s"]<=1 for r in reps)),
        perception=metrics,fixed_218=fixed,artifact_sha256=artifacts,physical_laps=None)
    from xml.etree import ElementTree
    regression=ElementTree.parse(root/"regression.xml").getroot().find("testsuite")
    evidence["shared_test_suite"]={k:regression.get(k) for k in ("tests","failures","errors")}
    save(root/"results.json",evidence)
    s=evidence["replacement"]
    a=strict["auto"]
    report=["# JETANK 최초 매트 자동 주행 시험","",
        "압축을 풀고 `JETANK_Field/02_Auto_Drive.ipynb`를 실행한 뒤 **자동 주행**을 누릅니다. PWM은 0.39입니다. 길을 다시 인식하면 자동 출발하며 **정지**를 누르면 직접 다시 켤 때까지 멈춥니다.","",
        "## 같은 조건의 가상 주행","",
        "| 조건 | 기존 완주 | 새 완주 | 기존 → 새 외곽선 노출 중 정지 | 기존 → 새 S자 오진입 |",
        "|---|---:|---:|---:|---:|"]
    for k,title in (("nominal","기본"),("left_weak","왼쪽 구동 13% 감소"),("right_weak","오른쪽 구동 13% 감소")):
        b,n=scores[k]["previous"],scores[k]["auto"]
        report.append("| %s | %d/%d | %d/%d | %d → %d | %d → %d |"%(title,b["laps"],b["lap_trials"],n["laps"],n["lap_trials"],b["visible_stops"],n["visible_stops"],b["wrong_branches"],n["wrong_branches"]))
    report.extend(["","완주는 순방향 누적 한 바퀴 이상과 지정 외곽 경로의 512개 구간 중 99% 이상 통과를 함께 요구합니다. 미완주 구간은 연속 이동 거리와 별도로 평가합니다. 비교의 기존판은 방향을 지정한 YellowJunction 배포판입니다. 두 버전 모두 실차 사진에서 맞춘 매트 색과 별도 실차 로그의 736개 프레임 간격·처리 지연 쌍을 사용합니다. 구동 응답은 추정값입니다.","",
        "S자 안에서 출발해 외곽선 합류 후 23·33cm 지점과 다음 코너를 순서대로 통과한 횟수는 **%d/6 → %d/6**입니다. 합류 직후 4.5·10.5·17.5cm의 세 지점과 다음 코너를 순서대로 통과한 횟수는 **%d/6 → %d/6**입니다."%(strict["previous"]["merges"],a["merges"],strict["previous"]["strict_merges"],a["strict_merges"])])
    report.extend(["","고정 시험의 세 번째 정방향 출발에는 실제 외곽선이 28픽셀만 보였습니다. 첫 후보는 여기서 출발하지 못해 5/6이었습니다. 같은 학습 가중치에서 모서리의 현재 영상 대비, 모델 확률, 회전 방향을 함께 확인하도록 보강했습니다. 같은 6개 자세는 회귀 재시험으로, 수정에 쓰지 않은 새 세 출발점·양방향은 독립 시험으로 평가했습니다. 새 자세에서는 기존판 %d/6, 새 버전 %d/6이었고 새 버전의 오진입 %d회, 보이는 길에서의 정지 %d회였습니다."%(extra["previous"]["laps"],extra["auto"]["laps"],extra["auto"]["wrong_branches"],extra["auto"]["visible_stops"])])
    report.extend(["","가상 카메라는 실차 사진 두 장에서 매트의 색과 밝기를 맞췄습니다. 보정에 쓰지 않은 세 번째 실차 사진의 매트 영역에서 RGB 평균 절대 오차가 255단계 중 %.2f에서 %.2f로 줄었습니다. 실제 선 중심의 위치 오차, 차체 회전 반경과 정지 거리는 이번 자료로 독립 실측할 수 없었습니다. [카메라 보정 전후 수치](evaluation/camera_comparison.json)"%(heldout["before_mae_dn"],heldout["after_mae_dn"])])
    report.append("")
    report.append("좌·우 구동을 각각 13% 줄이고 응답 시간을 0.15초에서 0.19초로 늘렸을 때 미완주한 세 시도는 각 2.5바퀴 이상 진행했습니다. 모두 512개 구간 중 506개(98.83%)를 지나 기존 99% 판정에 한 구간 모자랐습니다.")
    if gap:
        report.append("")
        report.append("정방향 S자 끝 한 자세는 원래 첫 영상에 길이 없어 정지 시험을 별도로 기록했습니다. 새 모델의 12프레임 중 이동 명령은 %d개입니다. 같은 자리에서 두 버전 모두 %.0f° 돌려 길이 보인 상태로 합류를 비교했습니다."%(gap[0]["blind_control_frames_moving"],abs(gap[0]["visibility_start_yaw_adjustment_deg"])))
    report.extend(["","![가상 한 바퀴 궤적](lap_comparison.png)","","![가상 합류 궤적](merge_comparison.png)","",
        "가상 차체 중심 오차는 두 차가 모두 실제 이동한 구간이 있는 %d개 시작 자세에서 비교했습니다. 자세별 평균을 다시 평균한 값은 %.1f → %.1fmm이고, 자세별 P95의 평균은 %.1f → %.1fmm입니다. 시작 자세별 공통 구간 수와 원시 궤적은 [주행 기록](simulation/nominal/trials.json)에 있습니다."%(len(match),std["baseline"]["mean_mm"],std["candidate"]["mean_mm"],std["baseline"]["p95_mm"],std["candidate"]["p95_mm"]),"",
        "## 인식과 정지·재출발","",
        "- 학습·검증·시험 분할은 각각 %d·%d·%d장입니다. 기존 Blender 사진 2,272장, 새 매트·배경 렌더 4,608장, 등록된 실차 정지사진 2장을 사용했습니다. 회전 예측에는 별도 기존 28×28 RGB 자료도 사용했습니다. 주행 중 S자 실차 원본은 이 학습에서 제외했습니다."%(evidence["split_counts"]["train"],evidence["split_counts"]["val"],evidence["split_counts"]["test"]),
        "- 새 독립 시험 %d장에서 가로 좌표가 나온 %d/%d개 목표점의 평균은 %.2fpx, P95는 %.2fpx입니다. 보이는 경로 누락은 %d/%d장, 실제 경로가 없는 영상에서 경로를 검출한 횟수는 %d/%d장입니다."%(metrics["images"],metrics["scored_points"],metrics["points"],metrics["mean_px"],metrics["p95_px"],metrics["miss"],metrics["visible"],metrics["false_visible"],metrics["absent"]),
        "- 고정 218장 전체에서 공통 목표점 %d/%d개의 오차는 %.2f → %.2fpx입니다. 그중 최초 매트 %d장에서는 %d/%d개에 대해 %.2f → %.2fpx입니다. 좌표를 내지 않은 목표점은 분모에 남겼습니다."%(fixed["all"]["reported_points"],fixed["all"]["visible_points"],fixed["all"]["old_paired_px"],fixed["all"]["candidate_px"],fixed["original"]["images"],fixed["original"]["reported_points"],fixed["original"]["visible_points"],fixed["original"]["old_paired_px"],fixed["original"]["candidate_px"]),
        "- 빈 바닥·그림자·인쇄물 등 10개 시퀀스에서 오출발 %d회, 길 소실 첫 프레임 정지 %d/10회, 교체 후 1초 이내 재출발 %d/10회였습니다."%(s["false_start"],s["first_zero"],s["restarts"]),"",
        "- 보라색 인쇄 근처에서 길이 없는 96개 자세를 재생하자 오출발이 %d회에서 %d회로 줄었습니다. 별도 96개 자세에서 매트와 카펫 경계를 길로 본 경우도 %d회에서 %d회로 바뀌었습니다. 최종 제어기를 고정한 뒤 새 시드로 생성한 가상 시험의 오출발은 %d/96회였고, 실제 검은 길도 보이는 짝 조건에서는 %d/96회 출발했습니다."%(replay["before_false_starts"],replay["after_false_starts"],seam["before_false_starts"],seam["after_false_starts"],fresh["false_starts"],fresh["visible_started"]),"",
        "- 추가 시드의 저장 영상 192장을 같은 배포본으로 재생한 결과는 오출발 %d/96회, 외곽선이 보일 때 출발 %d/96회입니다. 마지막 독립 시드에서 오출발한 두 장에는 매트와 카펫 사이에 그림자 또는 빛 번짐이 있었고, 출발을 놓친 한 장에는 그림자 아래 왼쪽 가장자리에 검은 길이 있었습니다. [최종 독립 시험의 프레임별 결과](release_print/audit.json) · [추가 시드](evaluation/extra_print.json)"%(extra_print["after_false_starts"],extra_print["after_visible_started"]),"",
        "## 저장된 실차 영상 재생","",
        "기존 %s 제어기의 실제 주행 원본 %d장을 재생했습니다. 판독 구간의 기록 PWM 설정은 %.2f였으며, 새 제어기 재생은 %.2f에서 실행했습니다. 사람이 판독한 17장에서 근점이 외곽선 폭 안에 있던 횟수는 실제 기록 %d장, 새 모델 재생 %d장입니다. 원래 양쪽 PWM이 0이었던 %d장 중 새 제어기가 이동 명령을 낸 장면은 %d장입니다. 실차 궤적과 완주율은 새 모델을 장착한 주행에서 확인해야 합니다."%(incident["recorded_controller"],incident["replayed_frames"],rows[0]["recorded_slider_pwm"],incident["pwm"],old_inside,incident["on_reviewed_ink"],len(old_off),now_moving),"",
        "![실차 재생](real_replay.png)","",
        "배포 ZIP의 실제 ONNX와 모터 대역으로 출발·정지·재출발과 원본 PNG 저장을 확인했습니다. 공통 회귀 테스트 중 두 구형 충돌 데이터 검사는 같은 사진 24장에서 좌표를 비트 단위로 비교해 실패했습니다. 이미지와 가시성 라벨은 동일했고 최대 차이는 %.2gpx입니다."%max(v["max_legacy_projection_diff_px"] for v in load(root/"legacy_precision.json")),"",
        "[학습 모델](model/road_following_auto.pt) · [JETANK ONNX](model/auto_track.onnx) · [출력 기준값](model/mask_reference.npz) · [데이터 목록](dataset/dataset.json)", "",
        "[수치와 SHA-256](results.json) · [인식 시험](evaluation/perception.json) · [소실·복귀 시험](evaluation/replacement.json) · [실차 프레임별 결과](evaluation/historical_incident.json)",""])
    (root/"REPORT.md").write_text("\n".join(report),encoding="utf8")
    return evidence


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("candidate",type=Path)
    p.add_argument("zip",type=Path)
    a=p.parse_args()
    make(OUTPUT,a.candidate,a.zip)
