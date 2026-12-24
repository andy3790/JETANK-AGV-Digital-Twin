"""Render the measured scene in the review surface, without replay poses or simulated travel."""
from base64 import b64decode
from datetime import datetime
from math import dist, pi
from PySide6.QtGui import QImage, QPolygonF, QTransform
from agv_system.panel_preview.model import NAMES, PADS
from agv_system.panel_preview.paint import MapLayer, LABEL, point, rect, project, text
from agv_system.phase12.fastest import fastest, LINKS, ROAD_SETUP, pad_order


def local(xy):
    return .47+.53*(xy[0]-.5), .51+.68*(xy[1]-.5)


class Camera:
    def __init__(self):
        self.fresh = False
        self.image = QImage()

    def update(self, model):
        pass


class MeasuredLayer(MapLayer):
    def paint_floor(self, p, m):
        if m.empty:
            text(p, 40, 235, 288, 44, "전방 영상에서 바닥 관측 대기 중", 14, "#bdd9ee")
            return
        if self.version != m.revision:
            self.image = QImage.fromData(b64decode(m.data["texture"]), "JPEG")
            self.version = m.revision
        unit = [(0,0),(1,0),(1,1),(0,1)]
        src = QPolygonF([point(*v) for v in unit])
        dst = QPolygonF([point(*project(*local(v))) for v in unit])
        tr = QTransform()
        if QTransform.quadToQuad(src, dst, tr):
            p.save()
            p.setTransform(tr, True)
            p.drawImage(rect(0,0,1,1), self.image)
            p.restore()


class Interface:
    cells = route = ()
    manual = True
    online = approved = archived = False
    motion = goal = plan = position = nearest = None
    pwm = 75
    heading = "ccw"
    location = "위치 대기"
    badge = "연결 대기"
    hint = "AGV 연결을 기다리고 있습니다."
    footer = "전방 영상 대기 중"
    revision = 0

    def __init__(self, panel, maps):
        self.panel, self.maps = panel, maps
        self.history = []
        self.show_scene(None)

    def log(self, message):
        self.history = [(datetime.now().strftime("%H:%M:%S"), message)] + self.history[:39]

    def clear_plan(self):
        self.plan = self.goal = None
        self.approved = False

    def show_scene(self, scene, archive=False):
        self.revision += 1
        self.archived = archive
        self.empty = scene is None
        self.data = scene or {}
        self.seen, self.centers, self.labels = set(), {}, {}
        self.position = None
        if not scene:
            return
        self.data = dict(scene, surface={})
        self.trail = [local(p) for p in scene["path"]]
        if not archive:
            self.position = local(scene["point"])
            self.yaw = scene["yaw"] - pi/2
        # Assign the closest available callout to a measured polygon.
        seats = list(LABEL.values())
        for z in sorted(scene["zones"], key=lambda item: -item["hits"]):
            k = z["key"]
            if k not in PADS or k in self.seen:
                continue
            self.seen.add(k)
            self.centers[k] = local(z["center"])
            self.data["surface"][k] = [local(p) for p in z["polygon"]]
            seat = min(seats, key=lambda v: dist(v, project(*self.centers[k])))
            self.labels[k] = seat
            seats.remove(seat)

    def save(self, slot):
        self.maps.save(slot, self.panel.snapshot if not self.archived else self.data, self.heading)

    def read(self, slot):
        return self.maps.read(slot)

    def speed(self, value):
        if self.motion or self.panel.client.held:
            return
        self.pwm = max(40, min(100, round(value)))
        self.panel.client.pad_speed = self.pwm / 100.
        if self.plan:
            self.preview(self.goal)

    def hold(self, direction):
        self.panel.press(direction)

    def relocate(self, origin, heading):
        self.clear_plan()
        self.nearest, self.heading = origin, heading
        self.location = NAMES[origin] + " 기준"

    def restore(self, scene, origin, heading):
        self.show_scene(scene, True)
        self.relocate(origin, heading)

    def route_to(self, goal):
        if goal is None:
            if self.nearest not in PADS:
                raise ValueError("loop origin")
            order = pad_order(self.heading)
            i = order.index(self.nearest)
            steps = list(order[i:]+order[:i+1])
            duration = sum(row[2 if self.heading=="ccw" else 3] for row in LINKS[:6])
            return dict(path=steps, seconds=ROAD_SETUP+duration*75/self.pwm,
                        direction=self.heading, pivot=None)
        if goal not in self.seen:
            raise ValueError("unknown destination")
        return fastest(goal, self.heading, self.pwm/100., origin=self.nearest)

    def preview(self, goal):
        self.clear_plan()
        try:
            self.plan = self.route_to(goal)
        except ValueError:
            return False
        self.goal = goal
        return True

    @property
    def plan_note(self):
        return "미리보기 · 경로 확인 완료" if self.approved else "미리보기 · 경로 검토"

    @property
    def plan_button(self):
        return "경로 확인 완료" if self.approved else "경로 승인"
