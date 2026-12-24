"""Shared 800 × 480 Qt surface. Default construction is the isolated PC preview."""
from time import monotonic
import os
from PySide6.QtCore import QTimer,Qt,QPointF,QRectF,QEvent
from PySide6.QtGui import QPainter,QColor,QFontDatabase
from PySide6.QtWidgets import QWidget,QApplication
from .model import Drive,ACTIONS,PADS,NAMES,COLORS,GRID
from .paint import (BLUE,INK,SUB,LINE,WHITE,RED,MapLayer,box,dot,line,text,icon,polygon,
                    LEFT,RIGHT,CENTER,font)

PAD={"forward":(557,152),"left":(479,253),"stop":(557,253),"right":(635,253),"back":(557,354)}
KEYS={Qt.Key_Up:"forward",Qt.Key_Down:"back",Qt.Key_Left:"left",Qt.Key_Right:"right",
      Qt.Key_W:"forward",Qt.Key_S:"back",Qt.Key_A:"left",Qt.Key_D:"right"}


def load_fonts():
    """Qt's offscreen platform may not enumerate Windows fonts."""
    folder = os.getenv("JETANK_FONT_DIR")
    if not folder and not QFontDatabase.families() and os.getenv("WINDIR"):
        folder = os.path.join(os.environ["WINDIR"], "Fonts")
    if folder:
        for name in ("NotoSansKR-VF.ttf", "malgun.ttf", "malgunbd.ttf", "segoeui.ttf", "segoeuib.ttf"):
            path = os.path.join(folder, name)
            if os.path.isfile(path):
                QFontDatabase.addApplicationFont(path)
        font.cache_clear()


class Console(QWidget):
    live_ui=False
    storage_name="이 PC"
    exit_title="미리보기 종료"
    exit_question="현재 PC에서 실행한 시안 창을 닫을까요?"
    fresh_question="저장하지 않은 지도는 사라집니다. 노랑에서 다시 시작할까요?"

    def __init__(self,model=None,*,camera=None,layer=None):
        super().__init__()
        load_fonts()
        self.m=model or Drive()
        self.default=self.m.data
        self.layer=layer or MapLayer()
        self.setWindowTitle("JETANK    |    통합 주행 화면   ·   PC 시안 2   ·   차량 미연결")
        self.setMinimumSize(800,480)
        area=QApplication.primaryScreen().availableGeometry()
        w=max(800,min(1200,int((area.width()-72)),int((area.height()-102)/.60)))
        self.resize(w,round(w*.6))
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.targets={}
        self.held=self.key=self.over=self.dialog=None
        self.notice=""
        self.records={}
        self.newgoal=None
        self.until=0
        self.ai_answer=""
        if camera is None:
            from .replay import Replay
            camera=Replay()
        self.camera=camera
        self.video_main=False
        self.last=monotonic()
        self.clock=QTimer(self)
        self.clock.setInterval(33)
        self.clock.timeout.connect(self.advance)
        self.clock.start()
        if not self.live_ui:
            label = "합성 예제" if getattr(camera, "synthetic", False) else "PC 미리보기"
            self.m.log(label + " 시작 · 실차 통신 없음")

    def dimensions(self):
        scale=min(self.width()/800.,self.height()/480.)
        return scale,(self.width()-800*scale)/2,(self.height()-480*scale)/2

    def local(self,pos):
        s,x,y=self.dimensions()
        return QPointF((pos.x()-x)/s,(pos.y()-y)/s)

    def action(self,k,x,y,w,h):
        self.targets[k]=QRectF(x,y,w,h)

    def at(self,pos):
        return next((k for k in reversed(self.targets) if self.targets[k].contains(pos)),None)

    def button(self,k,x,y,w,h,s="",glyph=None,style="normal",size=14,enabled=True):
        p=self.p
        chosen=self.held==k
        bg,fg,edge={
            "normal":(WHITE,INK,LINE),"clear":("#00000000",SUB,None),
            "dark":("#de223853",WHITE,"#435976"),"soft":("#e8f0ff",BLUE,None),
            "primary":(BLUE,WHITE,None),"danger":(RED,WHITE,None),
            "ghost":("#fff1f2","#ce3045",None),"on":("#ffffff",BLUE,"#cfddf5")
        }[style]
        if enabled:
            self.action(k,x,y,w,h)
            if chosen:
                bg,fg,edge="#143a91",WHITE,None
            elif self.over==k:
                bg={"dark":"#375579","danger":"#c32b3e","primary":"#144bcc","ghost":"#ffdde1"}.get(style,"#e2edff")
        else:
            bg,fg,edge="#ebf0f6","#8b9ab0",None
        box(p,x,y,w,h,9,bg,edge)
        if glyph:
            gap=7 if s else 0
            glyph_size=18 if s else 21
            length=pixels(s,size)
            left=x+(w-length-gap-glyph_size)/2
            icon(p,glyph,left+glyph_size/2,y+h/2,glyph_size,fg)
            if s:
                text(p,left+glyph_size+gap-1,y,length+3,h,s,size,fg)
        else:
            text(p,x,y,w,h,s,size,fg)

    def header(self):
        p=self.p
        box(p,0,0,800,57,0,WHITE)
        line(p,0,57,800,57)
        box(p,14,11,35,35,10,BLUE)
        polygon(p,[(20,36),(30,19),(35,19),(25,36)],WHITE)
        polygon(p,[(30,36),(36,25),(43,36),(38,36),(36,33),(34,36)],"#9cdafa")
        text(p,58,6,101,43,"JETANK",20,INK,True,LEFT)
        if getattr(self, "field", False):
            box(p,151,16,67,25,7,"#ba241a")
            text(p,151,16,67,25,"실차 제어",12,WHITE,True)
        else:
            box(p,151,16,67,25,7,"#edf2fa")
            label = "합성 예제" if getattr(self.camera, "synthetic", False) else "PC 시안"
            text(p,151,16,67,25,"모터 대역" if self.live_ui else label,12,SUB)
        left,width=(226,93) if self.live_ui else (253,117)
        box(p,left,7,width*2+3,43,11,"#edf2f9")
        for i,(key,title,glyph) in enumerate((("manual","수동","manual"),("auto","자동","auto"))):
            self.button(key,left+3+width*i,10,width-3,37,title,glyph,"on" if self.m.manual==(i==0) else "clear",15)
        self.button("records",535,9,113,39,"기록 · AI","logs","normal",13)
        line(p,661,16,661,41)
        self.button("expand",670,9,65,39,"","small" if self.isFullScreen() else "full","clear")
        self.button("quit",740,9,48,39,"","power","ghost")

    def speed(self,vertical):
        p,m=self.p,self.m
        c=SUB if not m.manual and m.motion else BLUE
        t=(m.pwm-40)/60
        if vertical:
            text(p,714,149,55,23,"속도",13,SUB)
            text(p,711,173,61,25,"%.2f"%(m.pwm/100),18,c)
            x,y=741,389-126*t
            line(p,x,263,x,389,"#dce6f4",7)
            line(p,x,389,x,y,c,7)
            self.button("plus",720,205,42,40,"","add")
            self.button("minus",720,405,42,40,"","minus")
            self.action("slider",718,249,46,154)
        else:
            text(p,480,321,125,26,"주행 속도",14,INK,True,LEFT)
            text(p,623,321,147,26,"PWM  %.2f"%(m.pwm/100),15,c,True,RIGHT)
            x,y=536+177*t,369
            line(p,536,y,713,y,"#dce6f4",7)
            line(p,536,y,x,y,c,7)
            self.button("minus",480,351,38,36,"","minus",enabled=not m.motion)
            self.button("plus",731,351,38,36,"","add",enabled=not m.motion)
            if not m.motion:
                self.action("slider",521,348,206,42)
        dot(p,x,y+1.5,12,"#19234970")
        dot(p,x,y,10,c,WHITE,3)

    def manual(self):
        p,m=self.p,self.m
        text(p,480,106,290,28,getattr(m,"hint","누르는 동안 이동하고 떼면 정지합니다."),13,SUB,False,LEFT)
        for k,(x,y) in PAD.items():
            moving=m.motion==k
            stop=k=="stop"
            active=stop or moving
            bg=(RED if stop else BLUE) if active else "#f2f6fc"
            fg=WHITE if active else INK
            if self.over==k and not active:
                bg="#e1ebfe"
            box(p,x,y+2,72,91,14,"#c8283f" if stop else "#d7e1f0")
            box(p,x,y,72,91,14,bg,None if active else "#d7e2ef")
            icon(p,k,x+36,y+31,29,WHITE if active else BLUE,2.65)
            text(p,x,y+51,72,25,"정지" if stop else ACTIONS[k],15,fg)
            self.action(k,x,y,72,91)
        self.speed(True)

    def automatic(self):
        p,m=self.p,self.m
        where="현재  " if m.motion else "출발  "
        location=where+m.location+"    ·    "+("반시계" if m.heading=="ccw" else "시계")+" 방향"
        self.button("locate",480,117,289,38,location if m.nearest else "출발 위치와 방향 확인","pin","normal",13,not m.motion)
        if m.motion=="road":
            box(p,480,166,289,144,12,"#e7f8f2")
            icon(p,"track",507,196,25,"#08775c")
            text(p,532,177,219,37,"기본 도로 주행 중",17,"#08775c",True,LEFT)
            text(p,496,214,266,29,"목적지 없이 도로를 따라갑니다.",14,INK,False,LEFT)
            text(p,496,241,266,29,"정지를 누를 때까지 계속 주행합니다.",13,SUB,False,LEFT)
            text(p,496,272,266,29,"전방 영상 기반 관측 중" if self.live_ui else "완료한 바퀴   %d"%m.laps,13,"#08775c",True,LEFT)
        elif m.plan:
            k=m.goal
            box(p,480,165,289,144,12,"#eff5ff")
            dot(p,499,190,6,COLORS.get(k,BLUE))
            text(p,513,172,161,35,NAMES[k]+" 작업 구역" if k else "한 바퀴 탐색",17,INK,True,LEFT)
            text(p,666,172,89,35,"약 %.1f초"%m.plan["seconds"],14,BLUE,True,RIGHT)
            path=" → ".join(NAMES.get(key,"분기") for key in m.plan["path"])
            if pixels(path,13)>260:
                path="전체 구역 순환 후 출발점 복귀" if not k else path.replace(" → ","·")
            text(p,494,207,267,30,path,13,INK,False,LEFT)
            direct="시계" if m.plan["direction"]=="cw" else "반시계"
            note=("180° 회전 후 " if m.plan["pivot"] else "")+direct+" 방향"
            text(p,494,236,258,26,note,13,SUB,False,LEFT)
            text(p,494,266,180,30,getattr(m,"plan_note",None) or ("시안에서만 이동 중" if m.motion else "출발 대기" if m.approved else "경로 확인 후 승인하세요"),13,BLUE,True,LEFT)
            if not m.motion:
                self.button("clear_plan",673,263,84,36,"선택 취소",None,"normal",13)
        else:
            text(p,480,160,135,36,"목적지 선택",14,INK,True,LEFT)
            self.button("loop",637,160,132,35,"한 바퀴 탐색","loop","soft",13)
            for i,k in enumerate(PADS):
                x,y=480+99*(i%3),200+49*(i//3)
                enable=k in m.seen and not (m.nearest==k and "부근" not in m.location)
                self.button("goal:"+k,x,y,91,42,"  "+NAMES[k],size=14,enabled=enable)
                dot(p,x+18,y+21,5,COLORS[k] if k in m.seen else "#bccadc")
            text(p,480,289,289,30,"목적지 없이 주행하려면 기본 도로 주행을 누르세요.",12,SUB,False,LEFT)
        self.speed(False)
        if not m.plan:
            self.button("road",480,400,181,51,"주행 중" if m.motion else "기본 도로 주행",
                        "track" if m.motion else "play","primary",16,not m.motion and m.online)
        else:
            self.button("go",480,400,181,51,getattr(m,"plan_button",None) or ("주행 중" if m.motion else "주행 시작" if m.approved else "경로 승인"),
                        "play" if m.approved else "check","primary",16,not m.motion and m.online and not (self.live_ui and m.approved))
        self.button("stop",670,400,99,51,"정지","stop","danger",15)

    def paintEvent(self,event):
        p=self.p=QPainter(self)
        try:
            p.setRenderHints(QPainter.Antialiasing|QPainter.SmoothPixmapTransform|QPainter.TextAntialiasing)
            p.fillRect(self.rect(),QColor("#dee6f1"))
            s,x,y=self.dimensions()
            p.translate(x,y)
            p.scale(s,s)
            p.setClipRect(QRectF(0,0,800,480))
            p.fillRect(QRectF(0,0,800,480),QColor("#eef3fa"))
            self.targets={}
            self.header()
            m=self.m
            self.layer.draw(p,m,self)
            self.button("swap",225,76,104,35,"화면 전환","swap","dark",13)
            self.button("library",337,76,101,35,"지도 관리","folder","dark",13)
            box(p,462,68,326,400,15,WHITE,"#dce5f1")
            text(p,480,80,182,31,"수동 조작" if m.manual else "자동 주행",19,INK,True,LEFT)
            state=getattr(m,"badge",None) or (ACTIONS.get(m.motion,"정지 중") if m.online else "연결 끊김")
            badge="#0a805d" if m.motion else "#475f80" if m.online else RED
            box(p,681,81,88,28,13,"#dcf7ec" if m.motion else "#edf3fa" if m.online else "#ffebed")
            dot(p,695,95,3.4,badge)
            text(p,701,81,64,28,state,13,badge)
            if m.manual:
                self.manual()
            else:
                self.automatic()
            if self.dialog:
                self.overlay()
            if self.notice and monotonic()<self.until:
                width=min(710,pixels(self.notice,14)+44)
                box(p,400-width/2,401,width,46,12,"#f4152c48","#47627e")
                text(p,400-width/2,402,width,43,self.notice,14,WHITE)
        finally:
            p.end()

    def frame(self,title,x=123,y=54,w=554,h=372):
        p=self.p
        p.fillRect(QRectF(0,0,800,480),QColor("#8d081a30"))
        self.targets={}
        box(p,x,y,w,h,17,WHITE)
        text(p,x+22,y+10,w-85,43,title,19,INK,True,LEFT)
        self.button("dismiss",x+w-56,y+9,41,40,"","close","clear")
        line(p,x+20,y+59,x+w-20,y+59)

    def overlay(self):
        p,m=self.p,self.m
        mode=self.dialog
        if mode=="library":
            self.frame("지도 관리")
            text(p,145,120,513,32,"관측한 바닥과 작업 구역을 "+self.storage_name+"에 저장합니다.",13,SUB,False,LEFT)
            for i in (1,2,3):
                y=159+(i-1)*62
                item=self.records.get(i)
                box(p,144,y,511,55,9,"#f3f7fc")
                icon(p,"layers",169,y+27,21,BLUE if item else "#95a7be")
                text(p,192,y,88,54,"지도 %02d"%i,15,INK,True,LEFT)
                detail=(item["saved"]+"   ·   %d곳"%len(item["areas"])) if item else "빈 저장 공간"
                text(p,265,y,195,54,detail,12,SUB,False,LEFT)
                self.button("save:"+str(i),459,y+8,89,39,"덮어쓰기" if item else "저장","save" if not item else None,"soft",13)
                self.button("load:"+str(i),555,y+8,90,39,"불러오기",None,"primary",13,bool(item))
            self.button("default",144,362,247,44,"실시간 관측으로 복귀" if getattr(m,"archived",False) else "기본 관측 지도","layers")
            self.button("new",400,362,255,44,"새로 관측하기","target","primary")
        elif mode=="position":
            self.frame("현재 위치 맞추기")
            text(p,145,122,520,32,"저장한 위치를 그대로 쓰지 않습니다. 출발 구역과 방향을 확인하세요.",13,SUB,False,LEFT)
            for i,k in enumerate(PADS):
                x,y=145+172*(i%3),165+53*(i//3)
                self.button("origin:"+k,x,y,164,45,NAMES[k],None,"soft" if self.anchor==k else "normal",15,k in self.pending_map["areas"])
                dot(p,x+34,y+22,5,COLORS[k])
            for i,k in enumerate(("ccw","cw")):
                self.button("face:"+k,145+259*i,283,251,47,"반시계 방향" if i==0 else "시계 방향",
                            None,"soft" if k==self.face else "normal")
            self.button("positioned",145,355,510,50,"위치 확인","check","primary",16)
        elif mode=="records":
            self.frame("기록 · AI 도우미",74,45,652,390)
            text(p,96,114,256,33,"최근 조작",15,INK,True,LEFT)
            for i,(time,msg) in enumerate(m.history[:6]):
                text(p,96,154+32*i,61,25,time,11,SUB,False,LEFT)
                text(p,158,154+32*i,206,25,msg,12,INK,True,LEFT)
            line(p,371,123,371,352)
            icon(p,"spark",403,132,20,BLUE)
            text(p,422,115,250,32,"AI 도우미  ·  예시 응답",15,INK,True,LEFT)
            self.button("summary",391,160,143,40,"작업 요약",None,"soft")
            self.button("suggest",542,160,162,40,"목적지 제안",None,"soft")
            for i,msg in enumerate((self.ai_answer or "PC 시안에서는 예시 응답만 표시합니다.\n실제 Qwen은 RPi 5에서 실행됩니다.").splitlines()):
                text(p,391,219+25*i,310,24,msg,13,SUB,False,LEFT)
            if self.ai_answer and self.suggested:
                self.button("suggested",391,298,314,40,"목적지로 선택","check","primary")
            self.button("network",96,370,256,45,"연결 끊김 체험" if m.online else "모의 연결 복구","wifi","normal",13)
            text(p,390,370,315,46,"MQTT · 모터 · 클라우드 연결 없음",13,SUB,False,LEFT)
        else:
            title,msg,label,style={
                "exit":(self.exit_title,self.exit_question,"종료","danger"),
                "replace":("지도 덮어쓰기","선택한 슬롯의 기존 지도를 현재 관측으로 교체할까요?","덮어쓰기","primary"),
                "fresh":("새 관측 시작",self.fresh_question,"새로 시작","primary"),
                "redirect":("목적지 변경",NAMES.get(self.newgoal,"")+" 구역까지 새 경로를 검토할까요?","경로 보기","primary")
            }[mode]
            self.frame(title,146,134,508,212)
            text(p,160,199,480,65,msg,14,INK,False)
            self.button("dismiss_dialog",167,281,226,45,"취소")
            self.button("confirm",402,281,230,45,label,None,style)

    def tell(self,message):
        self.notice=message
        self.until=monotonic()+2.2
        self.update()

    def halt(self,reason="정지"):
        self.key=self.held=None
        m=self.m
        m.stop(reason)
        m.plan=m.goal=None
        self.update()

    def open(self,name):
        self.halt("화면 전환으로 정지")
        self.dialog=name
        self.notice=""
        self.over=None
        if name=="library":
            self.records={}
            for slot in (1,2,3):
                try:
                    self.records[slot]=self.m.read(slot)
                except (OSError,ValueError,KeyError,TypeError):
                    self.tell("지도 %02d 파일을 확인하세요."%slot)
        if name=="records":
            self.ai_answer=""
            self.suggested=None
        self.update()

    def position_dialog(self,record):
        self.open("position")
        self.restoring=record is not None
        self.pending_map=record or dict(areas=self.m.seen)
        choices=self.pending_map["areas"]
        self.anchor=self.m.nearest if self.m.nearest in choices else next(k for k in PADS if k in choices)
        self.face=self.m.heading

    def store(self):
        try:
            self.m.save(self.slot)
            self.open("library")
            self.tell(self.storage_name+"에 지도 %02d 저장 완료"%self.slot)
        except OSError:
            self.tell("지도 저장 위치를 확인하세요.")

    def choose(self,k):
        m=self.m
        if m.preview(k):
            m.log(NAMES[k]+" 목적지 선택")
        else:
            self.tell("현재 위치입니다. 다른 구역을 선택하세요.")

    def click(self,key):
        self.notice=""
        m=self.m
        op,_,value=key.partition(":")
        if op in ("manual","auto"):
            if m.manual!=(op=="manual"):
                m.set_mode(op=="manual")
        elif op in ("swap","inset"):
            self.video_main=not self.video_main
            self.over=None
        elif op in ("records","library"):
            self.open(op)
        elif op in ("zone","pad","goal"):
            if m.motion and not m.manual:
                self.newgoal=value
                self.open("redirect")
            else:
                self.choose(value)
        elif key=="expand":
            self.full()
        elif key=="quit":
            self.open("exit")
        elif key=="stop":
            self.halt()
        elif key in ("minus","plus"):
            m.speed(m.pwm+(5 if key=="plus" else -5))
        elif key=="locate":
            self.position_dialog(None)
        elif key=="go":
            m.proceed()
        elif key=="road":
            m.start_road()
        elif key=="clear_plan":
            self.halt("경로 선택 취소")
        elif key=="loop":
            m.preview(None)
        elif key=="default":
            self.position_dialog(dict(map=self.default,cells=list(range(GRID*GRID)),areas=PADS))
        elif key=="new":
            self.open("fresh")
        elif op=="save":
            self.slot=int(value)
            if self.records.get(self.slot):
                self.open("replace")
            else:
                self.store()
        elif op=="load":
            self.position_dialog(self.records[int(value)])
        elif op=="origin":
            self.anchor=value
        elif op=="face":
            self.face=value
        elif key=="positioned":
            if self.restoring:
                m.restore(self.pending_map,self.anchor,self.face)
            else:
                m.relocate(self.anchor,self.face)
            self.dialog=None
            self.tell(NAMES[self.anchor]+" 기준으로 위치를 맞췄습니다.")
        elif key=="network":
            self.halt("통신 끊김")
            m.online=not m.online
            m.log("모의 연결 복구" if m.online else "모의 연결 끊김")
            self.dialog=None
            self.tell("모의 연결 복구 · 정지 유지" if m.online else "연결 끊김 · 기록 메뉴에서 복구하세요.")
        elif key=="summary":
            self.ai_answer=f"현재 위치는 {m.location}입니다.\n관측된 작업 구역은 {len(m.seen)}곳입니다.\n차량에는 명령을 전송하지 않았습니다."
            self.suggested=None
        elif key=="suggest":
            self.suggested=next((k for k in ("blue","green","red","orange","home","purple")
                                 if k in m.seen and k!=m.nearest),None)
            if self.suggested:
                self.ai_answer="예시 요청   "+NAMES[self.suggested]+" 구역으로 가고 싶어\n목적지 후보   "+NAMES[self.suggested]+" 작업 구역"
            else:
                self.ai_answer="먼저 다른 작업 구역을 관측하세요."
        elif key=="suggested":
            self.dialog=None
            self.choose(self.suggested)
        elif key in ("dismiss","dismiss_dialog"):
            self.dialog=None
        elif key=="confirm":
            mode,self.dialog=self.dialog,None
            if mode=="exit":
                self.closing=True
                self.close()
            elif mode=="replace":
                self.store()
            elif mode=="fresh":
                m.reset(False)
                m.log("새 관측 시작")
            elif mode=="redirect":
                self.choose(self.newgoal)
        self.update()

    def slide(self,pos):
        t=(389-pos.y())/126 if self.m.manual else (pos.x()-536)/177
        self.m.speed(40+60*t)

    def mousePressEvent(self,event):
        if event.button()!=Qt.LeftButton:
            return
        pos=self.local(event.position())
        k=self.at(pos)
        if self.key is not None and k not in ("swap","inset"):
            self.halt()
            return
        self.held=k
        if k in PAD and k!="stop":
            self.m.hold(k)
        elif k=="stop":
            self.halt()
        elif k=="slider":
            self.slide(pos)
        self.update()

    def mouseMoveEvent(self,event):
        pos=self.local(event.position())
        k=self.at(pos)
        if self.over!=k:
            self.setToolTip({"expand":"전체화면 전환 (F11) · 창으로 돌아가기 (Esc)",
                             "quit":self.exit_title,"swap":"주 화면 전환 (Tab)","inset":"주 화면으로 전환",
                             "slider":"주행 PWM · 0.40 ~ 1.00"}.get(k,""))
        self.over=k
        if self.held=="slider":
            self.slide(pos)
        elif self.held in PAD and self.held!=k:
            self.halt("버튼 이탈로 정지")
        self.setCursor(Qt.PointingHandCursor if k else Qt.ArrowCursor)
        self.update()

    def mouseReleaseEvent(self,event):
        if event.button()!=Qt.LeftButton:
            return
        k,self.held=self.held,None
        if k in PAD:
            self.halt("버튼 해제")
        elif k and k==self.at(self.local(event.position())):
            self.click(k)
        self.update()

    def keyPressEvent(self,event):
        if event.isAutoRepeat():
            return
        k=event.key()
        if k==Qt.Key_Escape:
            self.halt()
            if self.dialog:
                self.dialog=None
            elif self.isFullScreen():
                self.showNormal()
        elif k==Qt.Key_Space:
            self.halt()
        elif k==Qt.Key_F11:
            self.full()
        elif k==Qt.Key_Tab and not self.dialog:
            self.click("swap")
        elif not self.dialog and k in KEYS and self.m.manual and not self.held and not self.key:
            self.key=k
            self.m.hold(KEYS[k])
        self.update()

    def keyReleaseEvent(self,event):
        if not event.isAutoRepeat() and event.key()==self.key:
            self.halt("키 해제")

    def event(self,event):
        if hasattr(self,"m") and event.type() in (QEvent.WindowDeactivate,QEvent.Hide,QEvent.TouchCancel):
            self.halt("창 비활성화로 정지")
        return super().event(event)

    def closeEvent(self,event):
        self.halt()
        if getattr(self,"closing",False):
            event.accept()
        else:
            event.ignore()
            self.open("exit")

    def full(self):
        self.halt("화면 크기 변경")
        if self.isFullScreen():
            self.showNormal()
        else:
            self.showFullScreen()

    def advance(self):
        now=monotonic()
        if self.m.motion:
            self.m.tick(now-self.last)
            self.update()
        if self.notice and now>=self.until:
            self.notice=""
            self.update()
        self.last=now


def pixels(s,sz):
    from PySide6.QtGui import QFontMetricsF
    return QFontMetricsF(font(sz,True)).horizontalAdvance(s)
