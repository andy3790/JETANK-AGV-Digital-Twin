"""Korean controls for the JETANK v6 collision kit."""
from html import escape
import json
import base64
import os
import re
import secrets
import time
import ipywidgets as w
import lab
from replay import Replay
from virtual_track import outcomes, course, course_view
from io import BytesIO

def percent(x):
    return "—" if x is None else f"{x:.1%}"


def table(head, rows):
    def row(cells, tag):
        return "<tr>"+"".join(f'<{tag} style="padding:6px 12px;border-bottom:1px solid #bacad4;text-align:left">{escape(str(v))}</{tag}>' for v in cells)+"</tr>"
    return '<table style="width:100%;border-collapse:collapse;font-size:13px"><thead style="background:#e5f3f4;color:#104952">'+row(head,"th")+"</thead><tbody>"+"".join(row(r,"td") for r in rows)+"</tbody></table>"


def hint(text):
    return w.HTML(f'<div style="line-height:1.75;padding:6px 2px;white-space:normal">{text}</div>')


def flow(*items):
    return w.Box(items, layout=w.Layout(display="flex",flex_flow="row wrap",align_items="center",grid_gap="6px"))


def section(*items):
    return w.VBox(items, layout=w.Layout(padding="8px",grid_gap="6px",width="100%"))


def label(widget, width="280px"):
    widget.style.description_width = "92px"
    widget.layout.width = width
    widget.layout.max_width = "100%"
    return widget


def number(name, n, lo, hi):
    return label(w.BoundedIntText(description=name,value=n,min=lo,max=hi))


def thumbnail(content, size=130):
    data = base64.b64encode(content).decode("ascii")
    mime = "png" if content.startswith(b"\x89PNG") else "jpeg"
    return f'<img style="border-radius:7px" width="{size}" src="data:image/{mime};base64,{data}">'


def scene_table(paths):
    stats = [lab.summary(p) for p in paths]
    rows = [[name, *(sum(col) for col in zip(*(d[key] for d in stats)))]
            for key,name in (("train","학습"),("val","검증"),("test","시험"))]
    return table(["분할","사진","속도 적용 후","통과 동작","충돌 동작"],rows)


def history_chart(history):
    losses = [r["train_loss"] for r in history]
    ymax = max(max(losses),.0001)
    lines = []
    for i,y in enumerate(losses):
        x = 15+460*i/max(1,len(losses)-1)
        lines.append(f"{x:.1f},{78-65*y/ymax:.1f}")
    chart = ('<div style="margin-top:10px;font-weight:600">에폭별 학습 손실</div>'
             '<svg viewBox="0 0 490 92" width="100%" style="max-width:650px;background:#edf7f6;border-radius:8px">'
             f'<polyline points="{" ".join(lines)}" fill="none" stroke="#057672" stroke-width="2.5"/>'
             + "".join(f'<circle cx="{p.split(",")[0]}" cy="{p.split(",")[1]}" fill="#057672" r="3"/>' for p in lines) + '</svg>')
    rows = []
    for r in history[-12:][::-1]:
        v = r["validation"]["collision"]
        rows.append([r["epoch"],f'{r["train_loss"]:.5f}',percent(v["blocked_to_clear_rate"]),
                     percent(v["false_stop_rate"]),f'{r["seconds"]:.1f}초',"통과" if r["passes_non_regression"] else "—"])
    return chart+table(["최근 에폭","평균 손실","검증 미탐","검증 오정지","소요 시간","회귀 검사"],rows)


def report_html(report, examples):
    def row(name, s):
        return [name, s["blocked_count"], s["blocked_to_clear_count"], percent(s["blocked_to_clear_rate"]),
                s["clear_count"],percent(s["false_stop_rate"])]
    s = report["metrics"]
    scores = [row("전체",s)] + [row(lab.SCENES.get(k,k),v) for k,v in report["scenarios"].items()]
    body = f'<h3>{"검증" if report["split"]=="val" else "최종 시험"} · {report["epoch"]} 에폭 · 합성 사진 {report["images"]}장</h3>'
    if not s["blocked_count"] or not s["clear_count"]:
        body += "<b>한 종류의 정답이 없습니다. — 는 계산할 수 없는 비율입니다.</b>"
    body += table(["상황","충돌 동작","미탐 수","미탐률","통과 동작","오정지율"],scores)
    body += '<details><summary>최대 확률 기준 혼동행렬 보기</summary>'+table(
        ["정답 ↓ / 예측 →","통과","충돌","불명"],[[n,*r] for n,r in zip(["통과","충돌","불명"],s["confusion_true_by_pred"])])+"</details>"
    if examples:
        body += '<h4>오판 예시 · 동작별 통과 확률</h4><div style="display:flex;flex-wrap:wrap;gap:14px">'
        for (status,_),(path,action,probs,ego) in sorted(examples.items(),key=lambda x:x[0][0])[:8]:
            body += (f'<div>{thumbnail(path.read_bytes())}<br><b>{status} · {percent(probs[0])}</b>'
                     f'<br>{escape(action)}<br>{ego[0]:.2f} m/s · {ego[1]:.1f} rad/s</div>')
        body += '</div>'
    return body


def drive_table(results):
    rows, detail = [], []
    for i,r in enumerate(results,1):
        code = r["termination"]
        title = outcomes.ENDINGS.get(code,(code,""))[0]
        rows.append([i,r.get("seed","—"),str(r.get("contacts", int(r["collision"])))+"회",f'{r["distance_m"]:.3f}',
                     f'{100*r["max_cross_track_error_m"]:.1f}',r["off_track_events"],f"{title} ({code})"])
        stops = r.get("stop_reasons")
        if stops is None:
            stops = {k:n for k,n in r.get("stop_and_action_reasons",{}).items() if k in outcomes.REASONS}
        text = " · ".join(f"{outcomes.REASONS.get(k,k)} {n}장" for k,n in stops.items())
        last = outcomes.stop_text(r) if "final_stop_reason" in r else "이전 기록 · 전체 집계만 제공"
        passed = r.get("passed_at_s")
        verdict = "—" if not r.get("placement") else (f"{passed:.1f}초" if passed is not None else "미확인")
        phase = outcomes.PHASES.get(r.get("phase"),"—")
        if r.get("avoidance") == "road_only":
            phase += " · 도로 단독"
        detail.append([i,phase,verdict,last,text or "없음"])
    return (table(["회차","시드","충돌","거리(m)","최대 편차(cm)","이탈 수","종료 사유"],rows)
            +table(["회차","마지막 단계","통과 확인","종료 직전 주요 정지 사유","전체 정지 집계"],detail))


class CollisionLab:
    def __init__(self):
        self.buttons = []
        self.busy = False
        self.report_path = None
        self.progress = w.FloatProgress(min=0,max=1,layout=w.Layout(width="99%"),bar_style="info")
        self.message = w.HTML()
        self.model = label(w.Dropdown(description="평가 모델"),"550px")
        self.model.observe(self.model_changed,names="value")
        self.summary = w.HTML()
        self.data = w.VBox()
        self.resume = label(w.Dropdown(description="시작 가중치"),"550px")
        self.blender = label(w.Text(description="Blender 경로",placeholder="자동 탐색 · 필요할 때만 blender.exe 경로 입력"),"560px")
        self.backend = label(w.Dropdown(description="Cycles 렌더", options={
            "자동 · OptiX → CUDA → CPU":"AUTO", "NVIDIA OptiX":"OPTIX",
            "NVIDIA CUDA":"CUDA", "CPU":"CPU"}), "345px")
        self.render_info = hint("학습 장치와 별도로 선택합니다. 두 탭에 함께 적용됩니다.")
        self.train_output, self.eval_output, self.img_output, self.sim_output, self.gen_output = [w.HTML() for _ in range(5)]
        self.tabs = w.Tab(children=[self.training(),self.evaluation(),self.generation(),self.drive()])
        for i,title in enumerate(["학습","성능 평가","데이터 생성","가상 주행"]):
            self.tabs.set_title(i,title)
        self.refresh_data()
        self.refresh_models()
        device = lab.torch.cuda.get_device_name(0) if lab.torch.cuda.is_available() else "CPU"
        header = w.HTML('<div style="background:#113747;color:#e6fbf7;padding:17px 20px;border-radius:10px">'
                        '<span style="letter-spacing:2px;font-size:11px">JETANK　 /　 COLLISION LAB　 +　 V6</span>'
                        f'<div style="font-size:20px;margin-top:5px">충돌 감지 헤드</div>고정 백본 · 16개 동작 · 학습 기본 장치 {escape(device)}</div>')
        self.open_dir = w.Button(description="결과 폴더 열기",icon="folder-open",layout=w.Layout(width="155px"))
        self.open_dir.on_click(lambda _: self.open_result())
        self.location = w.HTML()
        self.folder = lab.HOME
        self.view = section(header,self.message,self.progress,self.tabs,flow(self.open_dir,self.location))
        self.place(self.replay.run.value or lab.HOME)
        self.status("준비 완료 · 학습할 데이터와 설정을 확인한 뒤 학습 시작을 누르세요.",0)

    def status(self, text, value=None):
        self.message.value = '<div style="white-space:normal;font-weight:600">'+escape(text)+'</div>'
        if value is not None:
            self.progress.value = value

    def render_event(self, line):
        if not line.startswith("JETANK_CYCLES "):
            return False
        info = json.loads(line.split(" ",1)[1])
        devices = ", ".join(info["devices"])
        self.render_info.value = f"<b>최근 렌더링</b>　{escape(info['backend'])} · {escape(devices)}"
        return True

    def place(self, path):
        self.folder = path
        self.location.value = "<code>"+escape(str(path.relative_to(lab.HOME.parent)))+"</code>"

    def open_result(self):
        if hasattr(os,"startfile"):
            os.startfile(self.folder)
        else:
            self.status(str(self.folder))

    def action(self, name, callback, style="primary"):
        button = w.Button(description=name,button_style=style,layout=w.Layout(width="165px",height="34px"))
        self.buttons.append(button)
        def run(_):
            if self.busy:
                return
            self.busy = True
            self.progress.bar_style = "info"
            self.status("입력과 파일을 확인하고 있습니다.",0)
            for b in self.buttons:
                b.disabled = True
            try:
                callback()
                self.progress.bar_style = "success"
                self.progress.value = 1
            except KeyboardInterrupt:
                self.status("사용자가 작업을 중단했습니다. 설정을 확인하고 다시 실행하세요.",0)
                self.progress.bar_style = "warning"
            except Exception as exc:
                self.progress.bar_style = "danger"
                message = str(exc)
                if "Blender with" in message:
                    message = "Blender를 찾을 수 없습니다. 데이터 생성 탭에서 blender.exe 경로를 지정하세요."
                elif "Blender failed" in message:
                    message = "렌더 장치를 자동 또는 CPU로 바꿔 보세요. " + message
                elif "out of memory" in message.lower():
                    message = "메모리가 부족합니다. 배치를 줄이거나 CPU를 선택하세요."
                self.status("실행 중단 · "+message)
            finally:
                self.busy = False
                for b in self.buttons:
                    b.disabled = False
        button.on_click(run)
        return button

    def refresh_data(self, extra=None):
        selected = set(self.selected()) if self.data.children else {lab.DATA/"02_standard/dataset.jsonl"}
        if extra:
            selected.add(extra)
        self.paths = lab.datasets()
        controls = []
        for name, path in self.paths.items():
            box = w.Checkbox(value=path in selected,description=name,indent=False,layout=w.Layout(width="99%"))
            box.observe(lambda _:self.describe(),names="value")
            controls.append(box)
        self.data.children = controls
        self.describe()

    def selected(self):
        return [self.paths[c.description] for c in self.data.children if c.value]

    def describe(self):
        paths = self.selected()
        self.summary.value = scene_table(paths) if paths else "학습할 묶음을 선택하세요."

    def refresh_models(self, path=None):
        items = lab.checkpoints()
        self.resume.options = {"공통 초기값으로 시작":None,**items}
        self.model.options = items or {"학습을 먼저 완료하세요":None}
        self.model.value = path or next(iter(items.values()),None)

    def model_changed(self, change):
        self.report_path = None
        self.eval_output.value = self.img_output.value = ""

    def training(self):
        self.title = label(w.Text(description="실험 이름",placeholder="예시  기본학습_01"))
        self.epochs = number("에폭",5,1,500)
        self.batch = label(w.Dropdown(description="배치 크기",options=[1,2,4,8,16,32,64,128],value=16))
        self.lr = label(w.FloatText(description="학습률",value=.001,step=.0001))
        self.decay = label(w.FloatText(description="가중치 감쇠",value=.01,step=.001))
        self.seed = number("학습 시드",42,0,2147483646)
        self.device = label(w.Dropdown(description="장치",options={"자동 선택":"auto","CPU":"cpu","NVIDIA GPU":"cuda"}))
        self.aux = number("사전 에폭",0,0,30)
        self.auxinfo = w.HTML()
        if lab.paired.ARCHIVE.exists():
            info = lab.read_json(lab.paired.ARCHIVE.with_suffix(".json"))
            text = (f"<b>선택　팀 사진으로 사전 학습</b>　학습 {info['images']['train']:,}장 · 검증 {info['images']['val']:,}장"
                    "<br>0은 건너뛰기, 1은 한 번 학습입니다. 직진 30cm 분류로 영상 특징을 먼저 익힌 뒤 위 데이터로 16개 동작을 학습합니다.")
        else:
            text = "팀 사진이 포함되지 않은 배포판입니다."
            self.aux.disabled = True
        return section(hint("<b>01　데이터 선택</b>　여러 묶음을 함께 쓸 수 있습니다. 각 사진에 속도 조건 5개를 적용합니다."),
                       self.data,self.summary,hint("<b>02　학습 설정</b>　첫 연습은 24장만 선택하고 에폭을 1로 설정하세요."),
                       flow(self.title,self.device),flow(self.epochs,self.batch),flow(self.lr,self.decay),flow(self.seed),self.resume,
                       hint(text), self.aux, self.action("학습 시작",self.fit,"success"), self.auxinfo,self.train_output)

    def fit(self):
        self.train_output.value = ""
        self.auxinfo.value = ""
        history = []
        epochs = self.epochs.value
        aux = self.aux.value
        started = time.monotonic()
        def pretrain(epoch, split, n, total, loss, cm):
            phase = "학습" if split=="train" else "검증"
            ratio = (epoch-1+(.95*n/total if split=="train" else .95+.05*n/total))/aux
            self.status(f"직진 사전 {phase} {epoch}/{aux} · {n}/{total}장 · 손실 {loss:.5f}",ratio*.5)
            if split=="val" and n==total:
                self.auxinfo.value = (f"<b>사전 학습 {epoch}회 · 직진 사진 검증</b>　"
                                      f"미탐 {cm[0,1]}/{cm[0].sum()} · 오정지 {cm[1,0]}/{cm[1].sum()} · 16개 동작 평가는 별도입니다.")
        def update(epoch, step, total, loss, record):
            ratio = (epoch-1 + step/total)/epochs
            msg = f"에폭 {epoch}/{epochs} · 배치 {step}/{total} · 손실 {loss:.5f} · {time.monotonic()-started:.0f}초 경과"
            self.status(msg+(" · 검증 중" if step==total and not record else ""),.5+ratio*.48 if aux else ratio*.98)
            if record:
                history.append(record)
                self.train_output.value = history_chart(history)
        path = lab.train(self.selected(),self.title.value,self.resume.value,update,
                         paired_epochs=aux,paired_progress=pretrain,
                         epochs=epochs,batch_size=self.batch.value,learning_rate=self.lr.value,
                         weight_decay=self.decay.value,seed=self.seed.value,device=self.device.value)
        self.refresh_models(path)
        self.place(path.parent)
        best = lab.read_json(path.parent.parent/"complete.json")["balanced"]["epoch"]
        self.status(f"학습 완료 · 검증 균형 {best} 에폭을 선택했습니다. 성능 평가 탭에서 확인하세요.")

    def evaluation(self):
        self.split = w.ToggleButtons(options={"검증 · 조건 비교":"val","시험 · 최종 확인":"test"})
        self.upload = w.FileUpload(accept=".jpg,.jpeg,.png",multiple=False,description="사진 선택")
        self.v = label(w.BoundedFloatText(description="속도 m/s",min=-.25,max=.25,value=0.,step=.01))
        self.omega = label(w.BoundedFloatText(description="각속도 rad/s",min=-2.5,max=2.5,value=0.,step=.1))
        return section(self.model,hint("검증 균형은 검증 미탐률과 오정지율의 평균이 가장 낮은 에폭입니다. 시험은 최종 모델을 고른 뒤 사용하세요."),self.split,
            hint("<b>미탐</b>은 충돌할 동작을 허용한 비율, <b>오정지</b>는 통과할 수 있는 동작을 막은 비율입니다. 둘 다 낮을수록 좋습니다."),
            flow(self.action("성능 평가 실행",self.evaluate),self.action("헤드 ZIP 저장",self.save,"success")),
            self.eval_output,hint("<b>사진 한 장으로 검사</b>　224×224 JPG 또는 PNG를 선택하세요. 정답이 없는 사진은 동작별 예측만 제공합니다."),
            flow(self.v,self.omega),flow(self.upload,self.action("사진 분석",self.predict)),self.img_output)

    def current(self):
        if self.model.value is None:
            raise ValueError("학습 탭에서 먼저 충돌 헤드를 학습하세요.")
        return self.model.value

    def evaluate(self):
        self.eval_output.value = ""
        self.status("학습에 쓰지 않은 장면의 16개 동작을 평가하고 있습니다.",.2)
        self.report_path = None
        path, report, examples = lab.evaluate(self.current(),self.split.value)
        self.report_path = path/"report.json"
        self.eval_output.value = report_html(report,examples)
        self.place(path)
        self.status("평가 완료 · 결과 폴더에 동작별 predictions.csv와 report.json을 저장했습니다.")

    def save(self):
        path = lab.export(self.current(),self.report_path)
        self.place(path.parent)
        self.status("저장 완료 · 결과 폴더의 collision_head.zip을 v6 통합 담당자에게 전달하세요.")

    def predict(self):
        path = self.current()
        if not self.upload.value:
            raise ValueError("카메라 사진을 선택하세요.")
        data = bytes(self.upload.value[0]["content"])
        out = lab.photo(path,data,self.v.value,self.omega.value)
        rows = [[a,*[percent(v) for v in prob],"통과" if go else "정지"] for a,prob,go in out]
        self.img_output.value = thumbnail(data,180)+table(["후보 동작","통과","충돌","불명","허용 판정"],rows)
        self.status("사진 분석 완료 · v는 전진 속도(mm/s), w는 회전 속도(mrad/s)입니다.")

    def generation(self):
        self.scenes = {k:w.Checkbox(value=k in ("obstacle","on_track","heading_error","black_distractor"),
                                     description=v,indent=False,layout=w.Layout(width="185px")) for k,v in lab.SCENES.items()}
        self.groups = number("상황별 장수",6,3,1000)
        self.gseed = number("장면 시드",secrets.randbelow(2_000_000_000),0,2147483646)
        self.count = w.HTML()
        def refresh(_=None):
            n = sum(c.value for c in self.scenes.values())*self.groups.value
            self.count.value = f"<b>총 {n:,}장</b> · 속도 조건 적용 후 {n*5:,}행 · Cycles 16샘플"
        for c in [*self.scenes.values(),self.groups]:
            c.observe(refresh,names="value")
        refresh()
        self.objects = label(w.IntRangeSlider(description="물체 수 목표",min=0,max=12,value=(2,5)),"455px")
        self.light = label(w.FloatRangeSlider(description="밝기 배수",min=.5,max=1.5,value=(.92,1.08),step=.01),"455px")
        return section(hint("<b>상황 선택</b>　물체 위치·모양과 카메라 시점이 자동으로 결정됩니다. 새 장면은 학습 목록에 추가됩니다."),
            flow(*self.scenes.values()),flow(self.groups,self.gseed),self.objects,self.light,
            hint("필수 물체가 있는 상황과 초기 겹침 제거에 따라 실제 물체 수가 달라집니다. 시드를 바꾸면 새 장면을 만듭니다."),
            self.blender,self.backend,self.render_info,self.count,self.action("데이터 생성 시작",self.generate,"success"),self.gen_output)

    def generate(self):
        self.gen_output.value = ""
        self.render_info.value = "Blender 장치 확인 중"
        def update(line):
            if self.render_event(line):
                return
            match = re.search(r"PJT8 (\d+)/(\d+) (\w+)",line)
            if not match:
                self.status(line)
                return
            i,total,scene = match.groups()
            elapsed = re.search(r"elapsed=([0-9.]+)s",line)
            avg = float(elapsed[1])/int(i) if elapsed else 0.
            detail = "라벨 계산 및 분할 중" if i==total else f"{lab.SCENES[scene]} · 촬영 약 {avg*(int(total)-int(i)):.0f}초 남음"
            self.status(f"촬영 {i}/{total} · 평균 {avg:.2f}초/장 · {detail}",.9*int(i)/int(total))
        manifest = lab.generate([k for k,c in self.scenes.items() if c.value],self.groups.value,self.objects.value,
                                self.light.value,self.gseed.value,self.blender.value.strip(),update,backend=self.backend.value)
        self.refresh_data(manifest)
        self.gseed.value = secrets.randbelow(2_000_000_000)
        self.place(manifest.parent)
        paths = list(dict.fromkeys(r["image"] for r in lab.read_jsonl(manifest)))[:6]
        self.gen_output.value = scene_table([manifest])+'<div style="display:flex;flex-wrap:wrap;gap:6px">'+''.join(
            thumbnail((manifest.parent/p).read_bytes()) for p in paths)+'</div>'
        self.status("생성 완료 · 학습 탭에서 새 묶음을 선택했습니다. 결과 폴더의 index.html에서 라벨을 확인하세요.")

    def drive(self):
        self.scenario = label(w.Dropdown(description="진입 상황",options={
            v:k for k,v in lab.SCENES.items() if k != "obstacle"}))
        self.placement = label(w.Dropdown(description="장애물 배치"),"330px")
        self.placement_hint = w.HTML()
        self.episodes = number("주행 횟수",1,1,100)
        self.duration = number("회당 초",12,1,120)
        self.simseed = number("시험 시드",90,0,2_000_000_000)
        self.follow = label(w.Dropdown(description="조향 방식",options={
            "최종 도로 추종 · 본선 복귀 우선":"rejoin", "영상 규칙 · 이전 버전":"tape",
            "고정 중앙 · 비교용":"fixed"}), "365px")
        self.avoidance = label(w.Dropdown(description="장애물 대응",options={
            "접촉 전 우회":"avoid", "정지 판단만 시험":"stop", "접촉 후 복구 시험":"recover"}),"335px")
        self.assist_hint = w.HTML()
        def assist(_=None):
            self.avoidance.disabled = self.follow.value!="rejoin"
            if self.avoidance.disabled:
                msg = "이전 조향을 비교합니다. 우회와 접촉 후 복구는 최종 도로 추종에서만 사용합니다."
            elif self.avoidance.value=="road_only":
                msg = "장애물 없는 비교 주행입니다. 같은 도로 조향을 사용하고 충돌 헤드의 전진 제한만 제외합니다. 충돌 헤드 평가에서 제외하세요."
            elif self.avoidance.value=="avoid":
                msg = "카메라로 확인한 전방 물체를 우회합니다. 충돌 헤드가 허용하는 방향이 없으면 정지합니다. 차체 뒷부분까지 통과했는지 보려면 12초 이상을 권장합니다."
            elif self.avoidance.value=="recover":
                msg = "접촉 전에는 본선 추종과 충돌 헤드만 사용합니다. 실제 접촉 시 조건이 맞으면 한 번 후진해 우회합니다. 복구해도 충돌입니다. 16초 이상을 권장합니다."
            else:
                msg = "추가 우회 없이 본선 조향과 충돌 헤드의 정지 판단을 평가합니다. 접촉하면 종료합니다."
            self.assist_hint.value = msg
        def reset_reference(_):
            if self.follow.value!="rejoin" and self.avoidance.value=="road_only":
                self.avoidance.value="stop"
            assist()
        self.follow.observe(reset_reference,names="value")
        self.avoidance.observe(assist,names="value")
        assist()
        history = w.FileUpload(accept=".json",multiple=False,description="이전 결과 읽기",
                               layout=w.Layout(width="205px"))
        old_result = w.HTML()
        def load_history(change):
            if not change["new"]:
                return
            try:
                report = json.loads(bytes(change["new"][0]["content"]).decode("utf-8-sig"))
                old_result.value = drive_table(report.get("results",[report]))
            except (KeyError,ValueError,TypeError,AttributeError,IndexError):
                old_result.value = "가상 주행 결과의 summary.json을 선택하세요."
        history.observe(load_history,names="value")
        def explain(_=None):
            mode = self.placement.value
            if mode=="block":
                msg = "차체가 선을 따라가면 닿는 물체 1개를 놓습니다. 예상 접촉은 정지 없이 진행했을 때의 이동 거리입니다."
                if self.duration.value < 3:
                    msg += " 짧은 시험은 접촉 전에 끝날 수 있어 3초 이상을 권장합니다."
            elif mode=="side":
                msg = "차체 폭과 여유 간격을 두고 길옆에 물체 1개를 놓습니다. 길옆 배치는 시드 90, 14초를 권장합니다."
            elif mode=="legacy":
                msg = "이전처럼 지도 전체에서 위치를 추첨합니다. 화면 밖에 놓일 수 있습니다."
            elif self.scenario.value=="black_distractor":
                msg = "검은 물체 2개와 가짜 선만 남깁니다."
            else:
                msg = "추가 물체 없이 선 추종을 확인합니다. 정상 진입에서 충돌 헤드가 전진을 막으면 장애물이 없어도 멈춥니다. 결과 표에서 정지 사유를 확인하세요."
            self.placement_hint.value = msg

        def choices(_=None):
            aligned = self.scenario.value in ("on_track","reverse")
            options = {"경로 차단 · 충돌 시험":"block","길옆 배치 · 통과 시험":"side"} if aligned else {}
            options["필수 물체만" if self.scenario.value=="black_distractor" else "장애물 없음"] = "required"
            options["이전 무작위 배치"] = "legacy"
            self.placement.options = options
            self.placement.value = next(iter(options.values()))
            explain()

        def comparison(_):
            current = self.avoidance.value
            options = {k:v for k,v in self.avoidance.options.items() if v!="road_only"}
            if self.placement.value=="required" and self.scenario.value in ("on_track","reverse"):
                options["도로 추종만 비교 · 충돌 판정 제외"] = "road_only"
            self.avoidance.options = options
            if current in options.values():
                self.avoidance.value = current
        self.placement.observe(comparison,names="value")
        self.scenario.observe(choices,names="value")
        self.placement.observe(explain,names="value")
        self.duration.observe(explain,names="value")
        choices()
        self.map_mode = w.ToggleButtons(options={"기존 매트":"mat","충돌 헤드 검증 코스":"course"},
                                        description="주행 맵",style={"button_width":"175px"})
        self.course_mode = label(w.Dropdown(description="시험 구간",
            options={meta[0]:key for key,meta in course.MODES.items()}),"345px")
        self.gap = label(w.Dropdown(description="통로 폭",
            options={f"{n}cm":n for n in course.GAPS}),"210px")
        self.first_open = label(w.Dropdown(description="첫 열린 길",
            options={"시드별 좌우 교대":0,"왼쪽":1,"오른쪽":-1}),"285px")
        self.probes = w.Checkbox(description="색·형상 43장 비교도 실행",value=True,indent=False)
        self.course_preview = w.Image(format="svg+xml",layout=w.Layout(width="100%",max_width="820px",
                                                                       max_height="310px",object_fit="contain"))
        self.course_note = w.HTML()
        course_box = section(flow(self.course_mode,self.gap,self.first_open),
            self.course_preview, self.course_note, self.probes,
            hint("색·형상 검사는 첫 시드로 한 번 실행합니다. 입체 20장과 바닥 표시 20장, 빈 길과 통로 3장을 비교합니다."))
        mat_box = section(flow(self.scenario,self.placement),self.placement_hint,
                          flow(self.follow,self.avoidance),self.assist_hint,
                          hint("경로 차단과 길옆 배치는 정상 진입·반대 방향에서 선택합니다. 같은 조건과 시드로 모델을 비교하세요."))
        def preview(_=None):
            key = self.course_mode.value
            route, _objects = course.layout_for(key,self.simseed.value,self.gap.value,self.first_open.value)
            self.course_preview.value = course_view.map_svg(route,_objects).encode()
            self.gap.layout.display = "" if key in ("full","gap") else "none"
            self.first_open.layout.display = "" if key=="full" else "none"
            desc = "　→　".join(f'{i} {s["title"]}' for i,s in enumerate(route["stages"],1))
            duration = course.MODES[key][2]
            goal = ("차단물 앞 20cm 이내에서 위험 판정으로 1초 이상 정지해야 성공합니다. 출발 정체는 실패입니다."
                    if route["stop_x"] is not None else "접촉 없이 모든 관문을 거쳐 결승선을 통과하면 성공입니다.")
            warning = ("<p style='color:#ad4319'>시간 제한이 짧아 결승에 도착하지 못할 수 있습니다.</p>"
                       if route["stop_x"] is None and self.duration.value < course.MODES[key][1]/.08 else "")
            self.course_note.value = (f"<b>첫 회차</b>　{desc}<br>{goal} 권장 {duration}초 · 차폭 20cm · 속도 8cm/s<br>"
                "카메라에서 이어지는 선과 충돌 헤드의 후보별 판단을 함께 사용합니다. 접촉하면 종료합니다. "
                "반복할 때마다 시드가 1 증가합니다."+warning)
        self.mat_seconds = self.duration.value
        def switch(change):
            active = self.map_mode.value=="course"
            mat_box.layout.display = "none" if active else ""
            course_box.layout.display = "" if active else "none"
            if change and change["owner"] is self.map_mode and active:
                self.mat_seconds = self.duration.value
            self.duration.value = course.MODES[self.course_mode.value][2] if active else self.mat_seconds
            preview()
        for control in (self.course_mode,self.map_mode):
            control.observe(switch,names="value")
        for control in (self.gap,self.first_open,self.simseed,self.duration):
            control.observe(preview,names="value")
        switch(None)
        self.replay = Replay(lab.RUNS)
        self.replay.run.observe(self.saved_drive, names="value")
        if self.replay.run.value is not None:
            self.saved_drive({"new":self.replay.run.value})
        return section(hint("<b>가상 주행</b>　기존 매트는 12_rejoin_priority, 충돌 헤드 검증 코스는 분기선 전용 영상 조향을 사용합니다."),
            self.model,self.map_mode,mat_box,course_box,flow(self.episodes,self.duration,self.simseed),
            self.blender,self.backend,self.render_info,
            hint("Blender가 가상 시간 1초당 약 10장을 렌더링합니다. 충돌이 없을 때도 정체와 이동 거리를 확인하세요."),
            self.action("가상 주행 시작",self.simulate),self.replay.view,self.sim_output,
            hint(outcomes.guide()),hint("이전 버전의 결과도 summary.json을 선택해 확인할 수 있습니다."),
            history, old_result)

    def simulate(self):
        self.replay.play.playing = False
        self.render_info.value = "Blender 장치 확인 중"
        probe_count = 0
        def update(line):
            nonlocal probe_count
            if self.render_event(line):
                return
            check = re.search(r"색·형상 비교 (\d+)/(\d+)",line)
            if check:
                probe_count = int(check[2])
                self.status(line,int(check[1])/(probe_count+self.episodes.value*self.duration.value*10))
                return
            step = re.search(r"주행 (\d+)/(\d+) · ([\d.]+)/(\d+)초",line)
            value = None
            if step:
                n = int(step[4])*10
                value = (probe_count+(int(step[1])-1)*n+float(step[3])*10)/(probe_count+n*int(step[2]))
            self.status(line,value)
        dest, report = lab.simulate(self.current(),self.scenario.value,self.episodes.value,
                                    self.duration.value,self.simseed.value,self.blender.value.strip(),update,
                                    backend=self.backend.value,steering=self.follow.value,placement=self.placement.value,
                                    avoidance=self.avoidance.value,
                                    course=self.course_mode.value if self.map_mode.value=="course" else None,
                                    gap_cm=self.gap.value, first_open=self.first_open.value, probes=self.probes.value)
        self.place(dest)
        self.replay.refresh(dest)
        self.render_drive(report)
        self.status("가상 주행 완료 · 가상 주행 시작 버튼 아래에서 바로 재생할 수 있습니다.")

    def saved_drive(self, change):
        dest = change["new"]
        if dest is None:
            return
        try:
            self.render_drive(lab.read_json(dest/"summary.json"))
            if hasattr(self, "location"):
                self.place(dest)
        except (OSError, KeyError, ValueError, TypeError):
            self.sim_output.value = "이전 집계 결과를 읽을 수 없습니다."

    def render_drive(self, report):
        placements = []
        for i,r in enumerate(report["results"]):
            trial = r.get("placement")
            if trial:
                hit = trial["nominal_contact_m"]
                contact = "통과 가능" if hit is None else f"{100*hit:.1f}cm"
                if hit is not None and hit > trial["nominal_travel_m"]:
                    contact += " · 시간 부족"
                placements.append([i+1,"차단" if hit is not None else "길옆",
                                   f'{100*trial["along_m"]:.1f}cm', f'{100*trial["lateral_m"]:+.1f}cm',
                                   contact, trial["visible_pixels"]])
        self.sim_output.value = (f'<h3>가상 충돌률 {percent(report["collision_rate"])} · 이동 정체 {report["stalled_episodes"]}회 · 새 구간 진행 없음 {report["no_route_progress_episodes"]}회</h3>'
                                 +drive_table(report["results"]))
        if report["results"] and report["results"][0].get("avoidance") == "road_only":
            self.sim_output.value = "<h3>도로 추종 단독 비교 · 충돌 헤드 판정 제외</h3>"+drive_table(report["results"])
        if placements:
            self.sim_output.value += ("<h4>출발 시 배치 · 기준선 주행 가정</h4>" +
                table(["회차","시험","경로 앞쪽","좌(+)·우(−)","예상 접촉","보이는 물체(px)"], placements))
        self.sim_output.value = ("<details><summary><b>전체 회차 평가표와 정지 사유 열기</b></summary>"
                                 + self.sim_output.value + "</details>")
        if report.get("results") and report["results"][0].get("course"):
            count = sum(r["success"] for r in report["results"])
            title = course.MODES[report["results"][0]["course"]][0]
            counts = {}
            for result in report["results"]:
                for number,stage in enumerate(result["stages"],1):
                    key = (number,stage["title"])
                    scores = counts.setdefault(key,dict(passed=0, failed=0, pending=0))
                    scores[stage["status"]] += 1
            totals = ""
            if len(report["results"])>1:
                totals = table(["관문","방향과 조건","통과","실패","미도달"],
                    [[i,name,c["passed"],c["failed"],c["pending"]] for (i,name),c in sorted(counts.items())])
            self.sim_output.value = (f'<h3>{title} · 성공 {count}/{len(report["results"])}회</h3>'
                + totals + self.sim_output.value)
        if report.get("probes"):
            def source(index):
                directory = self.replay.run.value
                path = (directory/"probes"/f"{index:02d}.png").resolve()
                if not path.is_relative_to(directory) or not path.is_file():
                    return ""
                with lab.Image.open(path) as image:
                    image.thumbnail((128,128))
                    fp = BytesIO()
                    image.save(fp,"JPEG",quality=90)
                return "data:image/jpeg;base64,"+base64.b64encode(fp.getvalue()).decode("ascii")
            self.sim_output.value += course_view.probe_card(report["probes"],source)
