"""Portable course maps and scorecards, shared between HTML files and the notebook."""
from html import escape
import math

if __package__:
    from .course import COLORS, SHAPES
else:
    from course import COLORS, SHAPES

STATUS = {"passed":("통과","#087669"), "failed":("실패","#bd4217"), "pending":("미도달","#657588")}


def map_svg(course, objects, rows=(), index=None, stages=None):
    start, finish = course["start"], course["finish"]
    scale = min(350, 800/(finish-start))
    width = round(scale*(finish-start))+144
    height = int(scale*.9)+104
    mid = height/2
    def x(v):
        return 72+(v-start)*scale
    def y(v):
        return mid-v*scale
    def point(a,b):
        return f"{x(a):.1f},{y(b):.1f}"
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" font-family="Malgun Gothic, sans-serif" font-size="15" text-anchor="middle">',
             f'<rect width="{width}" height="{height}" rx="14" fill="#f3f6f8"/>']
    for path in course["paths"]:
        points = " ".join(point(*p) for p in path)
        parts.append(f'<polyline points="{points}" fill="none" stroke="#647888" stroke-width="5" stroke-linejoin="round"/>')
    for k,caption in (("start","출발"),("finish","결승")):
        if k=="finish" and course["stop_x"] is not None:
            continue
        pos = x(course[k])
        parts.append(f'<path d="M {pos} {y(.22)} V {y(-.22)}" stroke="#1972ba" stroke-width="3" stroke-dasharray="6,4"/>')
        parts.append(f'<text x="{pos}" y="{height-17}" fill="#1b5485" font-weight="bold">{caption}</text>')
    for i,s in enumerate(stages or course["stages"],1):
        pos = x(s["x"])
        color = STATUS.get(s.get("status"),("", "#293e55"))[1]
        parts.append(f'<path d="M {pos} 46 V {y(.25)}" stroke="#98a7b5" stroke-dasharray="3 3"/>')
        parts.append(f'<circle cx="{pos}" cy="27" r="15" fill="{color}"/><text x="{pos}" y="32" fill="white">{i}</text>')
        if s["kind"] in ("gap","fork","stop"):
            caption = s["title"].replace("갈림길 · ","").replace(" 통로","")
            parts.append(f'<text x="{pos}" y="{height-17}" font-weight="bold" fill="{color}">{escape(caption)}</text>')
    for obj in objects:
        cx,cy = x(obj["x"]),y(obj["y"])
        color = "#"+"".join("%02x"%round(255*min(1,max(0,c))**(1/2.2)) for c in obj["color"])
        style = f'fill="{color}" stroke="#405161" stroke-width="1.5"'
        if obj["shape"] in ("sphere","cylinder"):
            r = obj["radius"]*scale
            parts.append(f'<circle cx="{cx}" cy="{cy}" r="{r}" {style}/>')
            if obj["shape"]=="sphere":
                parts.append(f'<circle cx="{cx-r*.3}" cy="{cy-r*.3}" r="{r*.25}" fill="white" opacity=".75"/>')
        else:
            w,h = obj["length"]*scale,obj["width"]*scale
            parts.append(f'<rect x="{cx-w/2}" y="{cy-h/2}" width="{w}" height="{h}" rx="2" {style}/>')
    if rows:
        current = index if index is not None else len(rows)
        poses = [r["pose_before"] for r in rows]+[rows[-1]["pose"]]
        for count,col in ((len(poses),"#9edcd6"), (current+1,"#038b7c")):
            points = " ".join(point(p["x"],p["y"]) for p in poses[:count])
            parts.append(f'<polyline points="{points}" fill="none" stroke="{col}" stroke-width="4"/>')
        here = poses[current]
        parts.append(f'<g transform="translate({point(here["x"],here["y"])}) rotate({-math.degrees(here["yaw"])}) scale({scale})">'
                     '<rect x="-.13" y="-.1" width=".26" height=".2" rx=".02" fill="#009487" fill-opacity=".30" stroke="#005950" stroke-width=".006"/>'
                     '<path fill="#005950" d="M .076 0 L -.04 .044 L -.04 -.044 Z"/></g>')
    return "".join(parts)+"</svg>"


def stage_card(result, objects):
    obj = {o["name"]:o for o in objects}
    body = []
    for i,s in enumerate(result["stages"],1):
        label,color = STATUS[s["status"]]
        when = f'{s["time_s"]:.1f}초' if "time_s" in s else ""
        detail = " · ".join(obj[k]["tone"]+" "+SHAPES[obj[k]["shape"]] for k in s.get("objects",[]) if k in obj)
        if "entry" in s:
            detail += " / 진입 "+s["entry"]
        if s["kind"] == "stop" and result.get("front_gap_m") is not None:
            detail += f' / 앞 여유 {result["front_gap_m"]*100:.1f}cm'
        body.append(f'<tr><td>{i}　{escape(s["title"])}</td><td style="color:{color}"><b>{label}</b></td>'
                    f'<td>{when}</td><td>{escape(detail)}</td></tr>')
    return ('<table style="width:100%;text-align:left;line-height:1.8"><thead><tr><th>관문</th><th>판정</th>'
            '<th>시점</th><th>장애물과 진입</th></tr></thead><tbody>'+"".join(body)+'</tbody></table>')


def probe_card(report, image_src):
    """Show threshold decisions separately from raw class probabilities."""
    def cell(row):
        clear, blocked, unknown = row["probabilities"]
        choice = "허용" if row["allow"] else "미허용"
        color = "#bf421c" if row["allow"]==row["hit"] else "#087669"
        return f'<b style="color:{color}">{choice}</b> <small>{clear:.0%}</small>'
    rows = report["rows"]
    pairs = {(r["shape"],r["tone"],r["kind"]):r for r in rows if r["shape"]}
    n = int(report["pairs"])
    title = (f'<h3>충돌 헤드 단독 검사 · 시드 {int(report["seed"])}</h3>'
             f'<p>입체 장애물에 직진 허용 <b>{int(report["unsafe_allows"])}/{n}</b>　'
             f'바닥 표시에서 직진 미허용 <b>{int(report["flat_rejections"])}/{n}</b>　'
             f'두 장면 모두 적절한 판정 <b>{int(report["paired_success"])}/{n}쌍</b></p>'
             '<p>정지 상태에서 16cm/s로 1.5초 직진할 후보를 검사했습니다. 같은 칸에서 입체 물체 / 바닥 표시 순으로 표시합니다. '
             '숫자는 통과 가능 확률이며 주황색은 물리적 접촉 예상과 어긋난 판단입니다. 미허용에는 판단 불명도 포함됩니다.</p>')
    table = ['<table style="width:100%;line-height:2"><tr><th>색상</th>']
    table.extend(f"<th>{shape}</th>" for shape in SHAPES.values())
    table.append("</tr>")
    for tone in COLORS:
        table.append(f'<tr><th>{tone}</th>')
        for shape in SHAPES:
            a,b = (cell(pairs[(shape,tone,k)]) for k in ("solid","flat"))
            table.append(f'<td>{a} / {b}</td>')
        table.append("</tr>")
    table.append("</table>")
    def name(r):
        if r["kind"]=="empty":
            return "빈 길"
        if r["kind"].startswith("gap_"):
            return escape(r["kind"].split("_")[1])+"cm 통로"
        return escape(r["tone"])+" "+SHAPES[r["shape"]]+(" 표시" if r["kind"]=="flat" else "")
    controls = "　".join(name(r)+" "+cell(r) for r in rows if not r["shape"])
    photos = []
    for i,r in enumerate(rows):
        src = image_src(i)
        if src:
            a,b,c = r["probabilities"]
            photos.append(f'<div style="width:145px;text-align:center"><img alt="{name(r)}" width="128" src="{escape(src)}"><br>'
                          f'{name(r)}<br>{cell(r)}<br><small>위험 {b:.0%} · 불명 {c:.0%}</small></div>')
    return (title+"".join(table)+f"<p>{controls}</p><details><summary>비교 영상과 판정 펼치기</summary>"
            '<div style="display:flex;flex-wrap:wrap;gap:10px">'+"".join(photos)+"</div></details>")
