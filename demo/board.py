"""Presentation surface for the recorded lap. Draw only evidence up to the current frame."""
from math import sin, cos, hypot
from PySide6.QtCore import Qt, QRectF
from PySide6.QtGui import QImage, QPainter, QPainterPath
from PySide6.QtWidgets import QWidget

from agv_system.panel_preview.paint import (BLUE, INK, LEFT, RIGHT, LINE, SUB, WHITE,
                                            box, dot, icon, line, polygon, text)
from agv_system.panel_preview.model import NAMES, COLORS
from agv_system.phase12.floor import SIZE, MASK
from .playback import observations
import cv2
import numpy as np

DARK = "#122239"
MINT = "#56eac7"
DIM = "#a0b6d4"
_footprint = cv2.findContours(MASK.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
OUTLINE = cv2.approxPolyDP(max(_footprint, key=cv2.contourArea), 2, True).reshape(-1, 2) - [82, 142]


def stamp(p, image, rect, radius):
    cut = QPainterPath()
    cut.addRoundedRect(rect, radius, radius)
    p.save()
    p.setClipPath(cut)
    p.drawImage(rect, image)
    p.restore()


class Board(QWidget):
    lap = None
    corrected = False
    still = None
    message = "합성 영상 준비 중"

    def paintEvent(self, _):
        with QPainter(self) as p:
            p.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
            lap = self.lap
            tile = lap.tile if lap else None
            if lap and self.corrected and lap.result and lap.result.tile:
                tile = lap.result.tile
            zones = observations(tile) if tile else {}
            h = self.height()
            w = self.width()
            panel = min(326, max(245, int(w*.294)))
            mw = w-panel-14
            box(p, 0, 0, mw, h, 16, DARK)
            p.save()
            p.translate(mw/2, h/2)
            side = min(h-44, mw-28)
            scale = side/518
            step = scale*42
            for i in range(-int(mw/step/2), int(mw/step/2)+1):
                line(p, i*step, 2-h/2, i*step, h/2-2, "#1d304a")
            for i in range(-int(h/step/2), int(h/step/2)+1):
                line(p, 2-mw/2, i*step, mw/2-2, i*step, "#1d304a")
            if lap and lap.frame >= 0:
                self.draw_map(p, lap, tile, zones, side, scale)
            else:
                dot(p, 0, -38, 36, "#1d385a", "#375372")
                icon(p, "layers", 0, -38, 34, "#8fc6ff")
                text(p, -240, 9, 480, 33, self.message, 19, WHITE)
                if lap:
                    text(p, -230, 46, 460, 24, "전방 카메라에 들어온 바닥부터 지도에 쌓입니다.", 13, DIM, False)
            p.restore()
            icon(p, "layers", 27, 26, 19, WHITE)
            text(p, 44, 9, 155, 32, "관측 지도", 16, WHITE, True, LEFT)
            if lap:
                state = ("보정 후" if self.corrected else "보정 전") if lap.ended else (
                    "재생 중" if lap.playing else "일시정지" if lap.frame >= 0 else "시작 전")
                box(p, mw-108, 13, 92, 27, 13, "#233c58")
                dot(p, mw-91, 26, 4, MINT if lap.playing or self.corrected else DIM)
                text(p, mw-81, 13, 60, 26, state, 12, WHITE)
                line(p, 20, h-24, 38, h-24, MINT, 3)
                text(p, 44, h-37, 80, 25, "추정 경로", 12, MINT, True, LEFT)
                polygon(p, [(119,h-24),(132,h-31),(132,h-17)], "#72a7ff")
                text(p, 139, h-37, 90, 25, "카메라 시야", 12, "#a7c9ff", True, LEFT)
                text(p, 20, h-37, mw-40, 25, f"{lap.frame+1} / {len(lap.times)} 프레임", 12, DIM, True, RIGHT)
            p.translate(mw+14, 0)
            box(p, 0, 0, panel-1, h-1, 15, WHITE, LINE)
            icon(p, "camera", 26, 26, 20, BLUE)
            text(p, 43, 10, 140, 32, "전방 영상", 16, INK, True, LEFT)
            text(p, 0, 9, panel-18, 34, "224 × 224", 12, SUB, True, RIGHT)
            size = min(panel-34, h-194)
            rect = QRectF((panel-size)/2, 50, size, size)
            image = self.still
            if lap and lap.camera is not None:
                image = QImage(lap.camera.data, 224, 224, 672, QImage.Format_BGR888)
            if image:
                stamp(p, image, rect, 10)
            y = (h+50+size-120)/2
            line(p, 17, y-5, panel-17, y-5, LINE)
            text(p, 18, y, 160, 34, "관측한 작업 구역", 14, INK, True, LEFT)
            text(p, 0, y, panel-20, 34, f"{len(zones)} / 6", 14, BLUE, True, RIGHT)
            cell = (panel-28)/3
            for i, (key, name) in enumerate(NAMES.items()):
                seen = key in zones
                x, row = 16+(i%3)*cell, y+39+(i//3)*39
                box(p, x, row, cell-5, 33, 8, "#eff5ff" if seen else "#f5f7fb")
                dot(p, x+15, row+16, 5, COLORS[key] if seen else "#d2dce9")
                text(p, x+22, row, cell-29, 32, name, 13, INK if seen else "#788aa3")

    def draw_map(self, p, lap, tile, zones, side, scale):
        # Both views use the same fixed viewport. No route texture or future poses.
        cx = int(SIZE/2) + (120 if lap.direction == "cw" else -120)
        cy = int(SIZE/2)
        def project(x, y):
            return (x-cx)*scale, (y-cy)*scale

        area = np.s_[cy-259:cy+259, cx-259:cx+259]
        mat = np.dstack((tile.grid[area], tile.observed[area]*255))
        p.drawImage(QRectF(-side/2, -side/2, side, side),
                    QImage(mat.data, 518, 518, 518*4, QImage.Format_ARGB32))
        points = [project(*pt) for pt in tile.trail]
        for a, b in zip(points, points[1:]):
            line(p, *a, *b, MINT, 2.7)
        x, y = project(*tile.pos)
        c, s = cos(tile.theta), sin(tile.theta)
        outline = [(x+scale*(c*u-s*v), y+scale*(s*u+c*v)) for u, v in OUTLINE]
        polygon(p, outline, "#342367ff", "#599bff", 1.5)
        for key, center in zones.items():
            tx, ty = project(*center)
            # Offset labels outward to keep the road and position arrow visible.
            margin = 59 if abs(tx) > 1.6*abs(ty) else 45
            factor = 1 + margin/max(1., hypot(tx, ty))
            tx, ty = tx*factor, ty*factor
            box(p, tx-31, ty-13, 62, 26, 9, "#f0172b47", "#62809d")
            dot(p, tx-18, ty, 4, COLORS[key])
            text(p, tx-10, ty-13, 37, 25, NAMES[key], 12, WHITE)
        dot(p, x, y, 22, "#502660eb")
        dot(p, x, y, 14, BLUE, WHITE, 2)
        polygon(p, [(x+c*u-s*v, y+s*u+c*v) for u,v in ((0,-9),(7,7),(0,3),(-7,7))], WHITE)
