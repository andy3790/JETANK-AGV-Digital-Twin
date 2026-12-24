"""Compare the same registered robot starts, including how far downstream the body reacquires the outer stripe."""
import argparse
import json
import math
from pathlib import Path

if __package__:
    from .report_fonts import malgun
else:
    from report_fonts import malgun
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'virtual_track'))
from reference_map import map_layout
from yellow_scenarios import routes, arc_for_direction


def rejoin(rows, outer, end, sign, body_length):
    anchor = None
    last = None
    best = 0.0
    for row in rows:
        p = row['pose']
        s, err = outer.nearest([p['x'], p['y']])
        offset = ((s - end) * sign + outer.length / 2) % outer.length - outer.length / 2
        dot = float(outer.tangent(s) * sign @ [math.cos(p['yaw']), math.sin(p['yaw'])])
        if row['sim_time_s'] > 14:
            break
        if err > 0.035 or dot < 0.82:
            last = anchor = None
            continue
        if anchor is None:
            if -0.04 <= offset <= body_length and err <= 0.026 and (dot >= 0.86):
                anchor = last = offset
            continue
        if offset < last - 0.004 or offset - last > 0.02:
            anchor = last = None
            continue
        best = max(best, offset - anchor)
        last = offset
        if offset - anchor >= 0.12:
            return dict(success=True,acquired_downstream_mm=round(1000*anchor,1),tracked_mm=round(1000*(offset-anchor),1),seconds=row["sim_time_s"])
    return dict(success=False, acquired_downstream_mm=None, tracked_mm=round(1000 * best, 1))


def results(folder, geometry):
    outer, branch, length = geometry
    items = {}
    for path in sorted(folder.glob('*/result.json')):
        item = json.loads(path.read_text())
        p = item['protocol']
        trace = [json.loads(s) for s in (path.parent / 'trajectory.jsonl').read_text().splitlines()]
        if p['kind'] in ('merge','tip'):
            sign = -1 if p['reverse'] else 1
            _, end, _ = arc_for_direction(outer, branch, sign)
            continuation = folder.with_name(folder.name+"_continued")/path.parent.name
            if (continuation/"result.json").is_file():
                extra = json.loads((continuation/"result.json").read_text())
                assert extra["protocol"].get("follow_through") and extra["first_rgb_sha256"] == item["first_rgb_sha256"]
                assert extra["start"]==item["start"] and extra["protocol"]["controller_hashes"]==item["protocol"]["controller_hashes"]
                full = [json.loads(line) for line in (continuation/"trajectory.jsonl").read_text().splitlines()]
                for old, new in zip(trace,full):
                    assert old["command"] == new["command"]
                trace = full
            score = rejoin(trace, outer, end, sign, length)
            score["observed_s"] = trace[-1]["sim_time_s"]
            if not score["success"] and item["success"] and score["observed_s"] < 14:
                score["success"] = None
            item["downstream"] = score
        items[path.parent.name] = item
    return items


def figure(a, geometry, base, new):
    W, H = (1320, 900)
    image=Image.new("RGB",(W,H),"#f6f7f4")
    dr = ImageDraw.Draw(image)
    def font(sz):
        p = malgun()
        return ImageFont.truetype(str(p), sz) if p.exists() else ImageFont.load_default()
    dr.text((25,12),"최초 매트 가상 주행  |  외곽선 유지와 S자 복귀",font=font(32),fill="#122f35")
    dr.text((25,62),"회색  지정 외곽선     노랑  S자     주황  기존 목표점 조향     청록  수정 조향     원  출발점     사각형  외곽선 복귀 후 12cm",font=font(20),fill="#374c53")
    outer, branch, _ = geometry
    for i, (kind, rev) in enumerate((('outer', False), ('outer', True), ('merge', False), ('merge', True))):
        x = 14 + i % 2 * 648
        y = 119 + i // 2 * 382
        dr.rounded_rectangle((x,y,x+630,y+363),12,fill="white",outline="#cdd8d9")
        sub = ('외곽선에서 출발' if kind == 'outer' else 'S자 위에서 출발') + '  ·  ' + ('역방향' if rev else '정방향')
        dr.text((x+15,y+7),sub,font=font(23),fill="#213e41")
        # Zoom the east side with equal x/y scale; the full trajectories remain in JSONL.
        low = -0.406 if kind == 'outer' or rev else -0.025
        high = 0.414 if kind == 'outer' or not rev else 0.02
        scale = 288 / (high - low)
        def pixels(xy):
            return [(int(x + 320 + (u - 0.28) * scale), int(y + 47 + (high - v) * scale)) for u, v in xy]
        panel = Image.new('RGB', (596, 300), 'white')
        pd = ImageDraw.Draw(panel)
        def loc(points):
            return [(u - x - 16, v - y - 46) for u, v in pixels(points)]
        pd.line(loc(np.vstack((outer.p,outer.p[0]))),fill="#9ba6a8",width=7)
        pd.line(loc(branch.p),fill="#dcc052",width=4)
        for folder,color in ((a.baseline,"#d76c2f"),(a.candidate,"#008f86")):
            for slot in range(3):
                name = '%s_%s_%s' % (kind, slot, 'rev' if rev else 'fwd')
                path = folder / name / 'trajectory.jsonl'
                continuation = folder.with_name(folder.name+"_continued")/name/"trajectory.jsonl"
                if kind=="merge" and continuation.is_file():
                    path=continuation
                if not path.exists():
                    continue
                trace = [json.loads(s) for s in path.read_text().splitlines()]
                result = (base if folder == a.baseline else new)[name]
                # Plot the first passage. Stop after the last ordered checkpoint, a downstream hold or 12 s.
                until = result.get('downstream', {}).get('seconds', 12.0)
                if kind=='outer' and result['success']:
                    until = min(until, result['seconds'])
                poses = [r['pose'] for r in trace if r['sim_time_s'] <= until + 0.25]
                xy = loc([[p['x'], p['y']] for p in poses])
                pd.line(xy, fill=color, width=2)
                if result.get("downstream",{}).get("success"):
                    at = min(trace,key=lambda sample:abs(sample["sim_time_s"]-until))["pose"]
                    u,v=loc([(at["x"],at["y"])])[0]
                    pd.rectangle((u-3,v-3,u+3,v+3),outline=color,width=2)
                u, v = xy[0]
                pd.ellipse((u-3,v-3,u+3,v+3),outline="#263e46",width=2)
        image.paste(panel, (x + 16, y + 46))
    image.save(a.output / 'yellow_trajectories.png', optimize=True)


def lap_figure(args, outer, branch):
    image=Image.new("RGB",(1100,636),"#f6f7f4")
    draw=ImageDraw.Draw(image)
    font_path=malgun()
    def font(size):
        return ImageFont.truetype(str(font_path),size) if font_path.exists() else ImageFont.load_default()
    draw.text((22,12),"최초 매트 한 바퀴 시험  |  PWM 0.39",font=font(30),fill="#183139")
    draw.text((22,60),"회색  지정 외곽선     노랑  S자     주황  기존 조향     청록  수정 조향     원  출발점",font=font(19),fill="#43545c")
    for i,dir_name in enumerate(("fwd","rev")):
        x = 12 + i*540
        draw.rounded_rectangle((x,108,x+525,620),radius=12,fill="white",outline="#ced8da")
        draw.text((x+16,116),"정방향 · 세 출발점" if i==0 else "역방향 · 세 출발점",font=font(22),fill="#193e42")
        def uv(path):
            return [(x+262+v[0]*536,384-v[1]*536) for v in path]
        draw.line(uv(np.vstack((outer.p,outer.p[0]))),fill="#aeb6b6",width=7)
        draw.line(uv(branch.p),fill="#dbbc4d",width=4)
        for folder,color in ((args.baseline,"#d9773f"),(args.candidate,"#00877e")):
            for slot in range(3):
                path=folder/("lap_%d_%s"%(slot,dir_name))/"trajectory.jsonl"
                poses=[json.loads(line)["pose"] for line in path.read_text().splitlines()]
                points=uv([(p["x"],p["y"]) for p in poses])
                draw.line(points,fill=color,width=2)
                u,v=points[0]
                draw.ellipse((u-4,v-4,u+4,v+4),outline="#23464a",width=2)
    image.save(args.output/"original_mat_laps.png",optimize=True)


def moving_errors(folder, name, outer):
    bins = {}
    with (folder/name/"trajectory.jsonl").open(encoding="utf8") as stream:
        for line in stream:
            frame = json.loads(line)
            start, end = frame["pose_before"], frame["pose"]
            travel = math.hypot(end["x"]-start["x"], end["y"]-start["y"])
            if travel < .00001:
                continue
            position, error = outer.nearest([end["x"],end["y"]])
            index = int(position/outer.length*128) % 128
            bins.setdefault(index, []).append((1000.*error,travel))
    return bins


def common_section_errors(old, new, names, outer):
    errors = [[],[]]
    coverage = {}
    for name in names:
        samples = [moving_errors(folder, name, outer) for folder in (old,new)]
        common = set(samples[0]) & set(samples[1])
        coverage[name] = len(common)
        if not common:
            continue
        for index in common:
            for side, bins in enumerate(samples):
                weights = sum(d for _,d in bins[index]) * len(common)
                errors[side].extend((e,d/weights) for e,d in bins[index])
    out = {"shared_bins_of_128": coverage}
    for key, values in zip(("baseline","candidate"),errors):
        a = np.asarray(sorted(values))
        total = a[:,1].sum()
        out[key] = {"mean_mm":float(np.average(a[:,0],weights=a[:,1])),
                    "p95_mm":float(a[np.searchsorted(a[:,1].cumsum(),.95*total),0])}
    return out


def main(a):
    cfg = json.loads((ROOT / 'virtual_track/config.json').read_text())
    outer, branch = routes(dict(reference_map=map_layout(cfg['track']['map_side_m'], cfg['track']['path_file'])))
    geometry = (outer, branch, cfg['robot']['length_m'])
    baseline = results(a.baseline, geometry)
    candidate = results(a.candidate, geometry)
    if not baseline or baseline.keys() != candidate.keys():
        raise ValueError('Unmatched trials')
    for name, b in baseline.items():
        c = candidate[name]
        assert b['first_rgb_sha256'] == c['first_rgb_sha256'] and b['start'] == c['start']
        for key in ('pwm', 'seed', 'model_sha256', 'kind', 'variant', 'reverse', 'visible_start', 'split'):
            assert b['protocol'][key] == c['protocol'][key]
    doc=dict(baseline=baseline,candidate=candidate,downstream_criterion=dict(max_entry_displacement_mm=geometry[2]*1000,
        minimum_contiguous_travel_mm=120.,max_initial_body_error_mm=26.,max_sustained_body_error_mm=35.,max_seconds=14.))
    if all(name.startswith("lap_") for name in baseline):
        doc["matched_moving_error"] = common_section_errors(a.baseline, a.candidate, baseline.keys(), outer)
    a.output.mkdir(parents=True, exist_ok=True)
    (a.output / 'matched_trials.json').write_text(json.dumps(doc, indent=1), encoding='utf8')
    if len(baseline) == 12:
        figure(a, geometry, baseline, candidate)
    if len(baseline) == 6 and all(n.startswith("lap_") for n in baseline):
        lap_figure(a, outer, branch)
    for group, items in (('old', baseline), ('new', candidate)):
        print(group, [(n, i['success'], i.get('downstream', {}).get('success')) for n, i in items.items()])


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for k in ('baseline', 'candidate', 'output'):
        p.add_argument(k, type=Path)
    main(p.parse_args())
