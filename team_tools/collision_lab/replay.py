"""Read saved simulation frames on demand. No renderer or browser server required."""
from html import escape
import json
import math
import os
from pathlib import Path
import re

import ipywidgets as w

from virtual_track import outcomes, course_view


def row(*items):
    return w.Box(items, layout=w.Layout(display="flex", flex_flow="row wrap",
                                       align_items="center", grid_gap="8px"))


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def overview(scene, config, rows):
    """Draw the recorded route and objects only in the viewer, after evaluation."""
    frame = scene["frame"]
    if frame.get("course"):
        return lambda i: course_view.map_svg(frame["course"],frame["objects"],rows,i).encode()
    path = frame["layout"]["points"]
    extent = max(.5, max(abs(v) for pt in path for v in pt[:2]) + .12)
    scale = 140 / extent

    def xy(x, y):
        return f"{150+x*scale:.1f},{150-y*scale:.1f}"

    def shape(p, length, width, fill, stroke):
        angle = -math.degrees(p["yaw"])
        size = f'x="{-length*scale/2}" y="{-width*scale/2}" width="{length*scale}" height="{width*scale}"'
        return (f'<g transform="translate({xy(p["x"],p["y"])}) rotate({angle})">'
                f'<rect {size} fill="{fill}" stroke="{stroke}" stroke-width="1.5" rx="2"/>')

    line = " ".join(xy(*pt[:2]) for pt in path + path[:1])
    trail = [xy(r["pose_before"]["x"], r["pose_before"]["y"]) for r in rows]
    end = rows[-1]["pose"]
    route = " ".join(trail + [xy(end["x"], end["y"])])
    base = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 300 300" width="300" height="300">'
            '<rect width="300" height="300" rx="8" fill="#f2f6f7"/>'
            f'<polyline points="{line}" stroke="#a8b6bd" stroke-width="5" fill="none"/>'
            f'<polyline points="{route}" stroke="#86cfca" stroke-width="3" fill="none"/>')
    for obj in frame.get("objects", []):
        if not obj.get("collidable", True):
            continue
        if obj["shape"] in ("sphere", "cylinder"):
            base += (f'<circle cx="{150+obj["x"]*scale}" cy="{150-obj["y"]*scale}" '
                     f'r="{scale*obj["radius"]}" fill="#cc5127"/>')
        else:
            base += shape(obj, obj["length"], obj["width"], "#cc5127", "#cc5127") + "</g>"
    robot = config["robot"]

    def at(index):
        pose = rows[index]["pose_before"]
        history = " ".join(trail[:index+1])
        body = shape(pose, robot["length_m"], robot["width_m"], "#007d7426", "#00564e")
        return (base + f'<polyline points="{history}" stroke="#007d74" stroke-width="3" fill="none"/>'
                + body + '<path d="M 13 0 L -8 9 L -8 -9 Z" fill="#00564e"/></g></svg>').encode()
    return at


class Replay:
    def __init__(self, runs):
        self.root = Path(runs).resolve()
        self.run = w.Dropdown(description="주행 기록", layout=w.Layout(width="540px", max_width="100%"))
        self.episode = w.Dropdown(description="회차", layout=w.Layout(width="355px", max_width="100%"))
        self.open = w.Button(description="상세 보고서 열기", icon="external-link",
                             layout=w.Layout(width="168px"))
        self.title, self.note, self.live = w.HTML(), w.HTML(), w.HTML()
        self.photo = w.Image(format="png", layout=w.Layout(width="224px", height="224px"))
        self.map = w.Image(format="svg+xml", layout=w.Layout(width="224px", height="224px"))
        self.play = w.Play(interval=100, repeat=False, show_repeat=False)
        self.seek = w.IntSlider(readout=False, layout=w.Layout(flex="1",min_width="155px"))
        self.link = w.jslink((self.play, "value"), (self.seek, "value"))
        self.jumps = row()
        self.gates, self.legend = w.HTML(), w.HTML()
        self.player = w.VBox([self.title,
            row(self.photo, self.map, self.live), row(self.play, self.seek), self.jumps,
            self.legend,self.gates])
        self.view = w.VBox([row(self.run, self.episode, self.open), self.note, self.player],
                           layout=w.Layout(border="1px solid #ccdadd", padding="11px"))
        self.rows = []
        self.updating = False
        self.run.observe(self._select_run, names="value")
        self.episode.observe(self._select_episode, names="value")
        self.seek.observe(self._draw, names="value")
        self.open.on_click(self._open)
        self.refresh()

    def refresh(self, latest=None):
        self.play.playing = False
        self.updating = True
        # Only completed lab runs, including sessions copied from another PC.
        locations = [p.parent for p in self.root.glob("*/sim/*/drive/summary.json")
                     if (p.parent/"index.html").is_file() and p.resolve().is_relative_to(self.root)]
        locations.sort(key=lambda d:d.parent.name, reverse=True)
        if latest is not None:
            latest = Path(latest).resolve()
            locations = [latest] + [d for d in locations if d != latest]
        self.run.options = [(f"{d.parent.name} · {d.parents[2].name}", d) for d in locations]
        self.run.index = 0 if locations else None
        self.view.layout.display = "" if locations else "none"
        self.updating = False
        self._select_run()

    def _select_run(self, *_):
        if self.updating or self.run.value is None:
            return
        self.updating = True
        self.play.playing = False
        self.note.value = ""
        try:
            directory = self.run.value
            if not directory.resolve().is_relative_to(self.root):
                raise ValueError("주행 기록 경로 오류")
            report = read(directory/"summary.json")
            self.results = report["results"]
            self.episode.options = [(f'{i+1}회 · 시드 {s.get("seed","—")} · {s["termination"]}',i)
                                    for i,s in enumerate(self.results)]
            self.episode.index = 0
        except (OSError, ValueError, KeyError, IndexError, TypeError):
            self._unavailable()
            return
        finally:
            self.updating = False
        self._select_episode()

    def _unavailable(self):
        self.open.disabled = True
        self.play.playing = False
        self.player.layout.display = "none"
        self.rows = []
        self.note.value = "재생할 기록을 찾지 못했습니다. 다른 주행을 선택하거나 결과 폴더를 확인하세요."

    def _select_episode(self, *_):
        if self.updating or self.episode.value is None:
            return
        self.play.playing = False
        self.rows = []
        self.seek.value = self.play.value = 0
        try:
            s = self.results[self.episode.value]
            name = s["directory"]
            if not re.fullmatch(r"episode_[0-9]+_[a-z_]+",name):
                raise ValueError("잘못된 회차")
            self.directory = (self.run.value/name).resolve()
            if not self.directory.is_relative_to(self.run.value):
                raise ValueError("회차 경로 오류")
            lines = (self.directory/"trajectory.jsonl").read_text(encoding="utf8").splitlines()
            self.rows = [json.loads(line) for line in lines if line.strip()]
            scene = read(self.directory/"scene.json")
            self.paint = overview(scene,read(self.directory/"config.json"),self.rows)
            self.stages = s.get("stages",[])
            self.map.layout.width = "550px" if self.stages else "224px"
            self.map.layout.max_width = "100%"
            self.map.layout.height = "auto" if self.stages else "224px"
            self.gates.value = course_view.stage_card(s, scene["frame"]["objects"]) if self.stages else ""
            self.legend.value = ("<small>명령 직전 카메라와 차체 · 회색 본선 · 연한 청록 전체 경로 · 진한 청록 이동 구간 · "
                                 + ("숫자는 관문 순서" if self.stages else "주황 장애물")+"</small>")
            self.seek.max = self.play.max = len(self.rows)-1
            self.seconds = self.rows[-1]["sim_time_s"]
            self.player.layout.display = ""
            self.open.disabled = not (self.directory/"index.html").is_file()
            self.note.value = ""
            code = s["termination"]
            title = outcomes.ENDINGS.get(code,(code,""))[0]
            passed = s.get("passed_at_s")
            passage = f"통과 {passed:.2f}초" if passed is not None else "통과 미확인" if s.get("placement") else ""
            resumed = next((event["time_s"] for event in s.get("phase_events", [])
                            if event["phase"] == "resumed"), None)
            if resumed is not None:
                passage += f"　본선 조향 재개 {resumed:.2f}초"
            label = "도로 추종 단독" if s.get("avoidance")=="road_only" else "회차 결과"
            self.title.value = (f'<p><b>{label}　{escape(title)}</b>　{self.seconds:.2f}초 · '
                                f'{100*s["distance_m"]:.1f}cm 이동 · 접촉 {int(s.get("contacts",s["collision"]))}회 · '
                                f'최대 편차 {100*s["max_cross_track_error_m"]:.1f}cm　{passage}</p>')
            self._events(s)
            self._draw()
        except (OSError, ValueError, KeyError, IndexError, TypeError):
            self._unavailable()

    def _events(self, summary):
        buttons = []
        def jump(index):
            self.play.playing = False
            self.seek.value = index
        def mark(index, name):
            b = w.Button(description=name, layout=w.Layout(width="auto"))
            b.on_click(lambda _: jump(index))
            buttons.append(b)
        mark(0, "출발")
        for number, stage in enumerate(summary.get("stages",[]),1):
            if "step" in stage:
                i = stage.get("entry_step",stage.get("crossing_step",stage["step"]))
                mark(max(0,i-12), f'{number} {stage["title"]}')
        for phase, caption in (("brake","접촉 제동"), ("out","우회 시작"),
                               ("return","복귀 시작"), ("resumed","본선 재개")):
            i = next((i for i,r in enumerate(self.rows) if r.get("phase")==phase),None)
            if i is not None:
                mark(i,caption)
        tail = summary.get("final_stop_frames",0)
        if 0 < tail <= len(self.rows):
            mark(len(self.rows)-tail, "연속 정지 시작")
        mark(len(self.rows)-1,"마지막 화면")
        self.jumps.children = buttons

    def _draw(self, *_):
        if not self.rows:
            return
        i = self.seek.value
        r = self.rows[i]
        try:
            # Never follow a path supplied by an imported report.
            path = self.directory/"frames"/f"{i:06d}.png"
            if not path.resolve().is_relative_to(self.directory):
                raise ValueError("영상 경로 오류")
            self.photo.value = path.read_bytes()
            self.map.value = self.paint(i)
            t = self.rows[i-1]["sim_time_s"] if i else 0.
            cmd = r["command"]
            w_turn = cmd["yaw_rate_rps"]
            motion = ("후진" if cmd["speed_mps"] < 0 else "좌회전" if w_turn > .05
                      else "우회전" if w_turn < -.05 else "직진")
            if cmd["action"] == "stop":
                motion = "정지 · " + outcomes.REASONS.get(cmd["reason"],cmd["reason"])
            phase = outcomes.PHASES.get(r.get("phase"),"주행")
            if "stage" in r:
                phase = f'{r["stage"]+1}　'+escape(self.stages[r["stage"]]["title"])
                if "clear_probability" in cmd:
                    phase += f'<br>선택 후보 통과 확률 {cmd["clear_probability"]:.1%}'
            self.live.value = (f'<div style="max-width:235px;white-space:normal;line-height:1.8">'
                               f'<b>{t:.2f} / {self.seconds:.2f}초</b><br>{phase}<br>{escape(motion)}'
                               f'<br>명령 속도 {cmd["speed_mps"]*100:.1f}cm/s'
                               f'<br>동작 후 편차 {r["cross_track_error_m"]*100:.1f}cm</div>')
        except (OSError, ValueError, KeyError, TypeError, IndexError):
            self._unavailable()

    def _open(self, _):
        path = self.directory/"index.html"
        try:
            if not path.resolve().is_relative_to(self.directory) or not path.is_file():
                raise FileNotFoundError()
            os.startfile(str(path))
        except (OSError, AttributeError):
            self.note.value = "상세 보고서 위치　"+escape(str(path))
