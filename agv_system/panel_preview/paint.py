"""Drawing primitives in the panel's 800 x 480 coordinate system."""
from functools import lru_cache
from math import cos,sin,pi
import base64

from PySide6.QtCore import Qt,QPointF,QRectF,QByteArray
from PySide6.QtGui import QColor,QPen,QFont,QPainter,QPainterPath,QImage,QPolygonF,QRadialGradient
from PySide6.QtSvg import QSvgRenderer

from .model import NAMES,COLORS,GRID

INK="#152541"
SUB="#5c708d"
BLUE="#245ee9"
LINE="#dce5f1"
WHITE="#ffffff"
NAVY="#10213a"
RED="#e13949"
point=QPointF
rect=QRectF
CENTER=Qt.AlignCenter
LEFT=Qt.AlignLeft|Qt.AlignVCenter
RIGHT=Qt.AlignRight|Qt.AlignVCenter
PATHS={
    "layers":"M2 8l10-5 10 5-10 5z M2 12l10 5 10-5 M2 16l10 5 10-5",
    "manual":"M5 6h14q2 0 3 10t-6-1h-8Q0 26 2 16T5 6z M6 11h4 M8 9v4 M15 12h.1 M18 10h.1",
    "auto":"M3 17a3 3 0 1 1 6 0 3 3 0 0 1-6 0 M9 17h8q4 0 4-4t-4-4H8q-4 0-4-3t4-3h9 M15 1l3 2-3 3",
    "logs":"M3 10a9 9 0 1 1 2 8 M3 4v6h6 M12 7v6l4 2",
    "folder":"M3 6q0-2 2-2h5l2 3h7q2 0 2 2v9q0 2-2 2H5q-2 0-2-2z M3 10h18",
    "camera":"M3 6h11q1 0 1 1v10q0 1-1 1H3q-1 0-1-1V7q0-1 1-1z M15 10l7-4v12l-7-4",
    "swap":"M3 7h17l-4-4 M21 17H4l4 4",
    "full":"M9 4H4v5 M15 4h5v5 M4 15v5h5 M20 15v5h-5",
    "small":"M4 9h5V4 M20 9h-5V4 M9 20v-5H4 M20 15h-5v5",
    "power":"M12 2v10 M6 5a9 9 0 1 0 12 0",
    "close":"M6 6l12 12 M6 18L18 6",
    "forward":"M12 21V3 M4 11l8-8 8 8",
    "back":"M12 3v18 M4 13l8 8 8-8",
    "left":"M20 20v-5q0-6-6-6H3 M10 2L3 9l7 7",
    "right":"M4 20v-5q0-6 6-6h11 M14 2l7 7-7 7",
    "stop":"M6 5h12q1 0 1 1v12q0 1-1 1H6q-1 0-1-1V6q0-1 1-1Z",
    "pin":"M12 22Q4 14 4 10a8 8 0 1 1 16 0q0 4-8 12z M15 10a3 3 0 1 1-6 0 3 3 0 0 1 6 0",
    "add":"M5 12h14 M12 5v14","minus":"M5 12h14","next":"M8 5l7 7-7 7",
    "save":"M4 3h13l4 4v14H3V3Z M7 3v6h9V3 M7 20v-6h10v6",
    "open":"M3 20v-14h7l2 3h8v3 M3 20l3-8h16l-3 8z",
    "check":"M4 12l5 5 11-11","play":"M6 3l14 9-14 9z",
    "loop":"M19 8a8 8 0 1 0 0 8 M20 3v6h-6",
    "target":"M4 12a8 8 0 1 1 16 0 8 8 0 0 1-16 0 M12 1v5 M12 18v5 M1 12h5 M18 12h5 M11 12h2",
    "wifi":"M2 8q10-9 20 0 M5 12q7-6 14 0 M9 16q3-3 6 0 M12 20v-.1",
    "spark":"M10 3q1 8 8 9-7 1-8 9-1-8-8-9 7-1 8-9Z M19 2v5 M16.5 4.5h5",
    "angle":"M5 19V9Q5 4 11 4h2q6 0 6 5v9 M14 14l5 5 4-5",
    "track":"M7 3v18 M17 3v18 M12 3v2 M12 11v2 M12 19v2",
}

@lru_cache(maxsize=160)
def symbol(name,color,weight):
    fill=color if name in ("stop","play") else "none"
    raw=(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
         f'<path fill="{fill}" stroke="{color}" stroke-width="{weight}" stroke-linecap="round" '
         f'stroke-linejoin="round" d="{PATHS[name]}"/></svg>')
    return QSvgRenderer(QByteArray(raw.encode()))

@lru_cache(maxsize=80)
def font(size,bold):
    f=QFont("Noto Sans KR")
    f.setFamilies(["Noto Sans KR","Malgun Gothic","NanumGothic","Segoe UI"])
    f.setPixelSize(size)
    f.setWeight(QFont.Weight.Bold if bold else QFont.Weight.Medium)
    f.setHintingPreference(QFont.PreferNoHinting)
    return f

def text(p,x,y,w,h,s,size=14,c=INK,b=True,align=CENTER):
    p.setFont(font(size,b))
    p.setPen(QColor(c))
    p.drawText(rect(x,y,w,h),align,s)

def icon(p,name,x,y,s,c=INK,weight=2):
    symbol(name,c,weight).render(p,rect(x-s/2,y-s/2,s,s))

def box(p,x,y,w,h,r,bg,edge=None,stroke=1):
    p.setBrush(QColor(bg) if isinstance(bg,str) else bg)
    p.setPen(QPen(QColor(edge),stroke) if edge else Qt.NoPen)
    p.drawRoundedRect(rect(x,y,w,h),r,r)

def dot(p,x,y,r,c,edge=None,width=1):
    p.setBrush(QColor(c))
    p.setPen(QPen(QColor(edge),width) if edge else Qt.NoPen)
    p.drawEllipse(point(x,y),r,r)

def line(p,x,y,x2,y2,c=LINE,n=1):
    p.setPen(QPen(QColor(c),n,Qt.SolidLine,Qt.RoundCap))
    p.drawLine(point(x,y),point(x2,y2))

def polygon(p,coords,c,edge=None,width=1):
    p.setPen(QPen(QColor(edge),width,Qt.SolidLine,Qt.RoundCap,Qt.RoundJoin) if edge else Qt.NoPen)
    p.setBrush(QColor(c))
    p.drawPolygon(QPolygonF([point(*v) for v in coords]))

def project(x,y):
    # Perspective floor with the origin at the centre of the recorded mosaic.
    return 193+(x-.5)*(491+160*(y-.5)),262+(y-.5)*395

def polyline(p,path,c,w,dashed=False):
    if len(path)<2:
        return
    pen=QPen(QColor(c),w,Qt.SolidLine,Qt.RoundCap,Qt.RoundJoin)
    if dashed:
        pen.setDashPattern([1.5,2.2])
    p.setPen(pen)
    p.setBrush(Qt.NoBrush)
    p.drawPolyline(QPolygonF([point(*project(*v)) for v in path]))

LABEL={"home":(385,279),"orange":(193,139),"green":(58,158),
       "purple":(57,344),"blue":(148,391),"red":(290,390)}

class MapLayer:
    def __init__(self):
        self.version=None
        self.image=None
        self.floor=None
        self.cells=-1

    def paint_floor(self,p,m):
        if m.revision!=self.version:
            self.image=QImage.fromData(base64.b64decode(m.data["texture"])).mirrored(True,True)
            self.version=m.revision
            self.cells=-1
        if self.cells!=len(m.cells):
            self.cells=len(m.cells)
            layer=QImage(876,706,QImage.Format_ARGB32_Premultiplied)
            layer.fill(Qt.transparent)
            q=QPainter(layer)
            q.setRenderHint(QPainter.SmoothPixmapTransform)
            q.scale(2,2)
            q.translate(-12,-68)
            for j in range(0,self.image.height(),2):
                y=j/self.image.height()
                a,b=project(0,y)
                w=project(1,y)[0]-a
                q.drawImage(rect(a,b,w,790/self.image.height()+.1),self.image,rect(0,j,self.image.width(),2))
            q.setCompositionMode(QPainter.CompositionMode_DestinationIn)
            q.save()
            q.translate(193,262)
            q.scale(.89,.745)
            shade=QRadialGradient(0,0,211)
            stops = [(0,0),(.24,15),(.39,208),(.5,242),(.62,235),(.74,127),(.94,0),(1,0)]
            if getattr(m, "synthetic", False):
                stops = [(0,236),(.75,246),(.87,158),(.98,0),(1,0)]
            for v,alpha in stops:
                shade.setColorAt(v,QColor(0,0,0,alpha))
            q.fillRect(rect(-350,-320,700,640),shade)
            q.restore()
            if len(m.cells)<GRID*GRID:
                mask=QImage(layer.size(),QImage.Format_ARGB32_Premultiplied)
                mask.fill(Qt.transparent)
                brush=QPainter(mask)
                brush.scale(2,2)
                brush.translate(-12,-68)
                for k in m.cells:
                    j,i=divmod(k,GRID)
                    x,y=project(i/GRID,j/GRID)
                    brush.fillRect(rect(x-.4,y-.4,10,7),Qt.white)
                brush.end()
                q.resetTransform()
                q.drawImage(0,0,mask)
            q.end()
            self.floor=layer
        p.drawImage(rect(12,68,438,353),self.floor)

    def map_body(self,p,m,ui=None):
        bg=QRadialGradient(229,240,278)
        bg.setColorAt(0,QColor("#243c56"))
        bg.setColorAt(1,QColor("#0d1d32"))
        p.fillRect(rect(12,68,438,400),bg)
        for i in range(-14,15):
            line(p,231+i*27,80,231+i*39,421,"#1a99b5d7",.72)
            line(p,12,260+i*23,450,260+i*23,"#1999b5d7",.72)
        self.paint_floor(p,m)
        if getattr(m,"empty",False):
            return
        labels=getattr(m,"labels",LABEL)
        if len(m.seen)==6 and len(m.cells)==GRID*GRID:
            polyline(p,m.track,"#95203548",4.4)
            polyline(p,m.track,"#c4edfbff",1.5,True)
        polyline(p,m.trail,"#40e9d1",3.2)
        if m.plan and m.route:
            path=[m.position]+m.route
            if m.goal is not None:
                polyline(p,path,"#0d3c81",6)
                polyline(p,path,"#50dfff",3)
        for k in m.seen:
            c=COLORS[k]
            shape=[project(*xy) for xy in m.data["surface"][k]]
            for dy in (4,2):
                polygon(p,[(x,y+dy) for x,y in shape],"#600b152a")
            polygon(p,shape,"#8e"+c[1:],c,2.5 if k==m.goal else 1.2)
            if ui is None:
                continue
            x,y=project(*m.centers[k])
            u,v=labels[k]
            line(p,x,y,u,v,"#dd"+c[1:],1.3)
            dot(p,x,y,3,c,"#f0f6ff")
        for k,(u,v) in labels.items():
            if ui is None or k not in m.seen:
                continue
            c=COLORS[k]
            active=k==m.goal
            box(p,u-33,v-15,66,30,9,WHITE if active else "#f012233b",c if active else "#516781",1.8 if active else .85)
            dot(p,u-19,v,5,c)
            text(p,u-11,v-15,39,30,NAMES[k],14,INK if active else WHITE)
            ui.action("zone:"+k,u-37,v-20,74,40)
            x,y=project(*m.centers[k])
            ui.action("pad:"+k,x-20,y-18,40,36)
        if m.position is None:
            return
        x,y=project(*m.position)
        def pt(dx,dy):
            a=m.yaw+pi/2
            return project(m.position[0]+(dx*cos(a)-dy*sin(a))/530,
                           m.position[1]+(dx*sin(a)+dy*cos(a))/530)
        polygon(p,[(x,y),pt(-42,-63),pt(42,-63)],"#4636ddfa","#7d66e8ff")
        dot(p,x,y,19,"#723978f4","#a2e7ffff",1.25)
        dot(p,x,y,14,BLUE,WHITE,2.5)
        p.save()
        p.translate(x,y)
        p.rotate(m.yaw*180/pi+90)
        polygon(p,[(0,-9),(7,7),(0,3),(-7,7)],WHITE)
        p.restore()

    def picture(self,p,camera,area):
        if camera.image.isNull():
            p.fillRect(area,QColor(NAVY))
            icon(p,"camera",area.center().x(),area.center().y(),32,"#7a96b3")
        else:
            p.drawImage(area,camera.image)
        if not camera.fresh:
            p.fillRect(area,QColor("#6f081629"))
            width=min(105,area.width())
            x=area.center().x()-width/2
            box(p,x,area.center().y()-16,width,32,8,"#dc10213a")
            text(p,x,area.center().y()-16,width,32,"영상 끊김",13,"#ffcf78")

    def draw(self,p,m,ui):
        p.save()
        clip=QPainterPath()
        clip.addRoundedRect(rect(12,68,438,400),15,15)
        p.setClipPath(clip)
        cam=ui.camera
        cam.update(m)
        if ui.video_main:
            p.fillRect(rect(12,68,438,400),QColor(NAVY))
            self.picture(p,cam,rect(79,117,304,304))
        else:
            self.map_body(p,m,ui)
        # Separate hit area for the inset; the miniature never selects a goal.
        x,y,w=317,125,120
        inset=QPainterPath()
        inset.addRoundedRect(rect(x,y,w,w),11,11)
        box(p,x-3,y-2,w+6,w+7,14,"#58051325")
        p.save()
        p.setClipPath(inset,Qt.IntersectClip)
        if ui.video_main:
            p.translate(x+w/2,y+49)
            p.scale(.393,.393)
            p.translate(-193,-262)
            self.map_body(p,m)
        else:
            self.picture(p,cam,rect(x,y,w,w))
        p.restore()
        p.save()
        p.setClipPath(inset,Qt.IntersectClip)
        p.fillRect(rect(x,y+w-25,w,25),QColor("#e60a1b31"))
        text(p,x+9,y+w-25,w-31,25,"관측 지도" if ui.video_main else "전방 영상" if ui.live_ui else "전방 기록",12,WHITE,True,LEFT)
        icon(p,"swap",x+w-17,y+w-12,15,WHITE)
        p.restore()
        box(p,x,y,w,w,11,"#00000000","#b5cff8" if ui.over=="inset" else "#6d859f",1.3)
        ui.action("inset",x,y,w,w)
        p.fillRect(rect(12,68,438,49),QColor("#d710213a"))
        icon(p,"camera" if ui.video_main else "layers",37,93,21,"#adceff")
        text(p,55,74,110,38,"전방 영상" if ui.video_main else "관측 지도",17,WHITE,True,LEFT)
        label=("실시간" if cam.fresh else "연결 대기") if ui.live_ui else "주행 기록"
        text(p,136,75,85,38,label if ui.video_main else "%d개 구역"%len(m.seen),12,"#abc2da",False,LEFT)
        p.fillRect(rect(12,421,438,47),QColor("#f50c1b2f"))
        line(p,12,421,450,421,"#324259")
        icon(p,"pin",36,444,17,"#81dcff")
        text(p,51,425,95,38,m.location,14,WHITE,True,LEFT)
        line(p,143,435,143,453,"#435369")
        if ui.live_ui:
            msg=m.footer
        elif m.motion=="road":
            msg="기본 도로 주행   ·   %d바퀴 완료"%m.laps
        elif m.motion:
            msg="관측 중   ·   %d회 갱신   ·   %d개 구역"%(m.sweeps,len(m.seen))
        elif m.plan:
            msg="목적지   "+NAMES.get(m.goal,"한 바퀴 탐색")+"    ·    "+("승인 완료" if m.approved else "경로 검토")
        elif not m.online:
            msg="연결 끊김   ·   마지막 화면"
        elif len(m.seen)<2:
            msg="이동하며 작업 구역을 찾아보세요"
        elif ui.video_main:
            msg="작은 지도를 누르면 확대됩니다"
        else:
            msg="지도에서 목적지를 선택하세요"
        text(p,158,425,280,38,msg,13,"#ceddef",False,LEFT)
        p.restore()
