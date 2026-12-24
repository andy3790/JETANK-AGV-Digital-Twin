"""Perspective view of only the observed floor. Qt does not receive a route geometry."""
import base64
from math import cos, sin
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QWidget
from agv_system.phase12.mat import COLORS,LABELS


class CourseMap(QWidget):
    picked = Signal(str)
    manage = Signal()

    def __init__(self):
        super().__init__()
        self.setMinimumSize(270,218)
        self.editable = True
        self.point = self.spec = self.scene = None
        self.previous = False
        self.blocked = set()
        self.hits = []
        self.polygons = []
        self.selectable = False
        self.selected = self.press = None
        self.image = QImage()
        self.inset = QImage()

    def render_scene(self,data):
        if data:
            # This print addresses pads by colour. A drifted second sighting
            # has no independent motor destination. Keep the stronger marker
            # in the picker and leave the original floor observations intact.
            zones = {}
            for z in data["zones"]:
                if z["key"] not in zones or z["hits"]>zones[z["key"]]["hits"]:
                    zones[z["key"]] = z
            data = dict(data,zones=list(zones.values()))
        if data and (not self.scene or self.scene["revision"]!=data["revision"]):
            self.image = QImage.fromData(base64.b64decode(data["texture"]))
            self.inset = QImage.fromData(base64.b64decode(data["camera"]))
        self.scene = data
        self.update()

    def mousePressEvent(self,event):
        self.press = event.position() if event.button()==Qt.LeftButton else None

    def mouseReleaseEvent(self,event):
        origin,self.press = self.press,None
        if origin is None or not (self.editable or self.selectable) or event.button()!=Qt.LeftButton:
            return
        p = event.position()
        if (p-origin).manhattanLength()>12:
            return
        if self.editable and p.y()<=44 and p.x()>=self.width()-102:
            self.manage.emit()
            return
        labels = [((rect.center()-p).manhattanLength(),k) for k,rect in self.hits if rect.contains(p)]
        if labels:
            self.picked.emit(min(labels)[1])
            return
        for k,polygon in reversed(self.polygons):
            if polygon.containsPoint(p,Qt.OddEvenFill):
                self.picked.emit(k)
                return

    def paintEvent(self,event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        width,height = self.width(),self.height()
        d = self.scene
        self.hits.clear()
        self.polygons.clear()
        p.fillRect(self.rect(),QColor("#172330"))
        font = p.font()
        def label(box,msg,color="#deebfa",size=13,bg=None):
            if bg:
                p.setPen(Qt.NoPen)
                p.setBrush(QColor(bg))
                p.drawRoundedRect(box,6,6)
            font.setPixelSize(size)
            font.setBold(True)
            p.setFont(font)
            p.setPen(QColor(color))
            p.drawText(box,Qt.AlignCenter,msg)
        if d:
            scale = min(width,(height-46)/.80)
            cw = d.get("direction")=="cw"
            def pt(x,y,z=0):
                if cw:
                    x,y = 1-x,1-y
                return QPointF(width/2+(x-.5)*scale,height*.50+(y-.5)*scale*.80-z)
            p.save()
            if cw:
                p.translate(width,height)
                p.rotate(180)
            p.drawImage(QRectF((width-scale)/2,(height-scale*.80)/2,scale,scale*.80),self.image)
            p.restore()
            p.setPen(QPen(QColor("#5ef5d3"),1.6))
            if len(d["path"])>1:
                p.drawPolyline(QPolygonF([pt(*v) for v in d["path"]]))
            labels = []
            for zone in d["zones"]:
                key = zone["key"]
                pts = zone["polygon"]
                col = QColor(COLORS[key])
                p.setPen(Qt.NoPen)
                p.setBrush(col.darker(165))
                for a,b in zip(pts,pts[1:]+pts[:1]):
                    p.drawPolygon(QPolygonF([pt(*a),pt(*b),pt(*b,5),pt(*a,5)]))
                active = (self.selected or (self.spec or {}).get("goal"))==key
                p.setPen(QPen(QColor("#ffffff") if active else col,3 if active else 1.5))
                col.setAlpha(98)
                p.setBrush(col)
                polygon = QPolygonF([pt(*v,5) for v in pts])
                self.polygons.append((key,polygon))
                p.drawPolygon(polygon)
                center = pt(*zone["center"],6)
                marker = pt(*d["point"])
                rx,ry = marker.x(),marker.y()
                top = center.y()-11
                if abs(center.x()-rx)<34 and abs(center.y()-ry)<28:
                    top = ry+16 if ry<height-61 else ry-44
                box = QRectF(center.x()-20,top,40,22)
                for dx,dy in ((0,0),(0,36),(0,-36),(52,0),(-52,0),(0,72),(0,-72)):
                    trial = box.translated(dx,dy)
                    if (trial.left()>=3 and trial.right()<=width-3 and trial.top()>=40
                            and trial.bottom()<=height-31 and not trial.adjusted(-11,-10,11,10).contains(marker)
                            and not any(r.intersects(trial.adjusted(-4,-5,4,5)) for _,r in self.hits)):
                        box = trial
                        break
                if (box.center()-center).manhattanLength()>22:
                    p.setPen(QPen(QColor("#ebf4ff"),1.1))
                    p.drawLine(center,box.center())
                labels.append((box,key,active))
                self.hits.append((key,box.adjusted(-5,-6,5,6)))
            if d["point"]:
                x,y=d["point"]
                a=d["yaw"]
                def robot(dx,dy,z):
                    return pt(x+(dx*cos(a)-dy*sin(a))/scale,
                              y+(dx*sin(a)+dy*cos(a))/scale,z)
                base = [(-9,-11),(9,-11),(9,11),(-9,11)]
                for z in range(7):
                    p.setPen(Qt.NoPen)
                    p.setBrush(QColor("#223c52" if z<6 else "#8896a8" if d["stale"] else "#0963ae"))
                    p.drawPolygon(QPolygonF([robot(u,v,z) for u,v in base]))
                p.setPen(QPen(QColor("#ffffff"),2.25))
                p.drawPolyline(QPolygonF([robot(-5,2,7),robot(0,-6,7),robot(5,2,7)]))
            for box,key,active in labels:
                label(box,LABELS[key],"#102743" if active else "white",12,
                      "#ffffff" if active else "#1554af" if self.selectable else "#bf0a2039")
            if not self.inset.isNull():
                p.drawImage(QRectF(5,height-66,61,61),self.inset)
            label(QRectF(9,7,124,29),"마지막 관측" if d["stale"] else "관측  %d장"%d["frames"])
            status = (d.get("loop") or {}).get("status")
            caption = ("루프 보정 완료" if status=="closed" else "보정 보류" if status
                       else "지역 지도 %d"%(d["lost"]+1))
            label(QRectF(70,height-31,width-76,25),
                  "구역 터치로 목적지 변경" if self.selectable else caption+"   ·   구역 %d"%len(d["zones"]))
        else:
            label(QRectF(0,height/2-35,width,29),"전방 카메라 관측 대기","white",16)
            label(QRectF(0,height/2,width,24),"주행하면서 지도가 생성됩니다","#8ea8c1",12)
        if self.editable:
            label(QRectF(width-96,5,90,34),"차단 %d곳"%len(self.blocked) if self.blocked else "구간 설정",
                  "#ff9b9b" if self.blocked else "#e5f1ff",12,"#314961")
        p.end()
