from __future__ import annotations

import math
import time
from enum import Enum
from math import cos, radians, sin

import numpy as np
import pyqtgraph.opengl as gl
from PyQt6.QtCore import QPointF, Qt, QTimer
from PyQt6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen, QVector3D
from PyQt6.QtWidgets import QWidget

from .geometry import RADAR_HALF_SECTOR_DEG, RangeProfile
from .model import EMPTY, Scene


class Source(Enum):
    HYBRID = "Гибрид"
    LIDAR = "Лидар"
    SONAR = "Сонар"


LIDAR_COLOR = "#56d9b8"
SONAR_COLOR = "#e8c477"
GLASS_COLOR = "#45a9ff"
ABSORBER_COLOR = "#ff974e"
TARGET_COLOR = "#ff5e67"


def distance_label(distance: float, profile: RangeProfile) -> str:
    if profile.limit < 1.5:
        return f"{round(distance * 100)} см"
    return f"{distance:.2f}".replace(".", ",") + " м"


class RadarView(QWidget):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.source = Source.HYBRID
        self.profile = RangeProfile.for_cm(400)
        self.scene: Scene | None = None
        self._sweep_from: float | None = None
        self._sweep_to: float | None = None
        self._sweep_at = 0.0
        self._animator = QTimer(self)
        self._animator.setInterval(33)
        self._animator.timeout.connect(self._animate)
        self._animator.start()
        self.setMinimumHeight(310)

    def _animate(self) -> None:
        if self.isVisible() and self._sweep_to is not None:
            self.update()

    def set_scene(self, scene: Scene) -> None:
        if self._sweep_to != scene.yaw:
            now = time.monotonic()
            self._sweep_from = self._angle(now)
            self._sweep_to = scene.yaw
            self._sweep_at = now
        self.scene = scene
        self.profile = scene.range
        self.update()

    def set_source(self, source: Source) -> None:
        self.source = source
        self.update()

    def _angle(self, now: float) -> float | None:
        if self._sweep_from is None or self._sweep_to is None:
            return self._sweep_to
        fraction = min(1.0, (now - self._sweep_at) / 0.065)
        return self._sweep_from + fraction * (self._sweep_to - self._sweep_from)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor("#071715"))
        painter.setFont(QFont("Segoe UI", 10))
        now = time.monotonic()
        origin = QPointF(self.width() / 2, self.height() - 46)
        scale = min((origin.y() - 35) / self.profile.limit,
                    (origin.x() - 95) / (self.profile.limit * sin(radians(RADAR_HALF_SECTOR_DEG))))

        def xy(x: float, y: float) -> QPointF:
            return QPointF(origin.x() + x * scale, origin.y() - y * scale)

        def polar(radius: float, angle: float) -> QPointF:
            return xy(radius * sin(radians(angle)), radius * cos(radians(angle)))

        beam = self._angle(now)
        scene = self.scene
        if self.source == Source.SONAR:
            sonar_cone = scene.sonar_cone if scene is not None else EMPTY
            if len(sonar_cone):
                axis = np.mean(sonar_cone[1:] - sonar_cone[0], axis=0)
                beam = math.degrees(math.atan2(axis[0], axis[1]))
            else:
                beam = None
        if beam is not None and scene is not None:
            for i in range(12, 0, -1):
                angle = beam - scene.direction * i * 0.9
                next_angle = angle + scene.direction * 0.94
                if abs(angle) >= RADAR_HALF_SECTOR_DEG or abs(next_angle) >= RADAR_HALF_SECTOR_DEG:
                    continue
                path = QPainterPath(origin)
                path.lineTo(polar(self.profile.limit, angle))
                path.lineTo(polar(self.profile.limit, next_angle))
                path.closeSubpath()
                painter.fillPath(path, QColor(58, 225, 172, 48 - i * 3))

        for radius in self.profile.rings:
            path = QPainterPath(polar(radius, -RADAR_HALF_SECTOR_DEG))
            for angle in range(-RADAR_HALF_SECTOR_DEG + 1, RADAR_HALF_SECTOR_DEG + 1):
                path.lineTo(polar(radius, angle))
            painter.setPen(QPen(QColor("#386353" if radius == self.profile.limit else "#234a40"), 1.1))
            painter.drawPath(path)
            painter.setPen(QColor("#85ae9e"))
            label = distance_label(radius, self.profile)
            pos = polar(radius, -RADAR_HALF_SECTOR_DEG)
            painter.drawText(pos + QPointF(-painter.fontMetrics().horizontalAdvance(label) - 13, 4), label)
        for angle in range(-RADAR_HALF_SECTOR_DEG, RADAR_HALF_SECTOR_DEG + 1, 10):
            outside = abs(angle) == RADAR_HALF_SECTOR_DEG
            painter.setPen(QPen(QColor("#386353" if outside else "#19382e"), 1.1))
            painter.drawLine(origin, polar(self.profile.limit, angle))
            if angle % 20 == 0:
                painter.setPen(QColor("#85ae9e"))
                label = f"{angle:+d}°" if angle else "0°"
                pos = polar(self.profile.limit, angle)
                painter.drawText(pos + QPointF(-painter.fontMetrics().horizontalAdvance(label) / 2, -11), label)

        if scene is not None:
            if self.source != Source.SONAR:
                painter.setPen(QPen(QColor("#8872cbb1"), 1.7))
                previous = None
                for x, y, _ in scene.outline:
                    if not math.isfinite(x):
                        previous = None
                        continue
                    point = xy(x, y)
                    if previous is not None and (point - previous).manhattanLength() < scale * self.profile.limit * 0.25:
                        painter.drawLine(previous, point)
                    previous = point
                self._points(painter, scene.lidar, xy, "#9047ba99", 2.4)
            if self.source == Source.SONAR:
                self._points(painter, scene.sonar, xy, SONAR_COLOR, 2.8)
            if self.source == Source.HYBRID:
                self._points(painter, scene.glass, xy, GLASS_COLOR, 4.2)
                self._points(painter, scene.absorber, xy, ABSORBER_COLOR, 3.8)

        if beam is not None and abs(beam) <= RADAR_HALF_SECTOR_DEG:
            painter.setPen(QPen(QColor("#5077ffd7"), 5))
            painter.drawLine(origin, polar(self.profile.limit, beam))
            painter.setPen(QPen(QColor("#84ffdc"), 1.35))
            painter.drawLine(origin, polar(self.profile.limit, beam))

        if scene is not None and self.source != Source.SONAR:
            for marker in scene.markers:
                if not self.profile.step_radar:
                    previous = None
                    previous_stamp = 0.0
                    for stamp, (x, y, _) in marker.path:
                        alpha = max(0, min(145, int((1 - (now - stamp) / 3) * 145)))
                        if alpha == 0:
                            continue
                        point = xy(x, y)
                        if previous is not None:
                            painter.setPen(QPen(QColor(255, 94, 103, alpha), 1.7))
                            painter.drawLine(previous, point)
                        previous = point
                        previous_stamp = stamp
                if marker.visible:
                    x, y, _ = marker.center
                    point = xy(x, y)
                    age = max(0.0, now - marker.seen)
                    pulse = (1 + sin(now * 8)) / 2
                    radius = 5 if self.profile.step_radar else 8 + 5 * pulse
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    painter.setPen(QPen(QColor(255, 94, 103, 165 if age < 0.42 else 95), 1.4))
                    painter.drawEllipse(point, radius, radius)
                    painter.setPen(Qt.PenStyle.NoPen)
                    painter.setBrush(QColor(TARGET_COLOR))
                    painter.drawEllipse(point, 4.0, 4.0)
                    self._marker_label(painter, point, distance_label(math.hypot(x, y), self.profile))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#79e1bf"))
        painter.drawEllipse(origin, 3, 3)

    def _marker_label(self, painter: QPainter, center: QPointF, label: str) -> None:
        painter.setPen(QColor("#ffd1d2"))
        width = painter.fontMetrics().horizontalAdvance(label)
        left = min(center.x() + 15, self.width() - width - 15)
        painter.drawText(QPointF(left, max(21, center.y() - 13)), label)

    @staticmethod
    def _points(painter, points, project, color, size) -> None:
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(color))
        for x, y, _ in points:
            painter.drawEllipse(project(x, y), size, size)


def _rgba(hex_color: str, opacity: float = 1.0) -> tuple[float, float, float, float]:
    color = QColor(hex_color)
    return color.redF(), color.greenF(), color.blueF(), opacity


class RoomView(gl.GLViewWidget):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setBackgroundColor("#081715")
        self.source = Source.HYBRID
        self.scene: Scene | None = None
        self.grid = gl.GLGridItem()
        self.grid.setColor((66, 128, 111, 105))
        self.grid.setDepthValue(-20)
        self.addItem(self.grid)
        self.static = self._scatter(LIDAR_COLOR, 4, 0.74)
        self.sonar = self._scatter(SONAR_COLOR, 7, 0.68)
        self.glass = self._scatter(GLASS_COLOR, 12)
        self.absorber = self._scatter(ABSORBER_COLOR, 10)
        self.targets = self._scatter(TARGET_COLOR, 14)
        self.lidar_beam = gl.GLLinePlotItem(pos=EMPTY, color=_rgba(LIDAR_COLOR, 0.32), mode="lines")
        self.sonar_beam = gl.GLLinePlotItem(pos=EMPTY, color=_rgba(SONAR_COLOR, 0.32), mode="lines")
        self.addItem(self.lidar_beam)
        self.addItem(self.sonar_beam)
        self.setCameraPosition(elevation=27, azimuth=-57)
        self.set_range(RangeProfile.for_cm(400))

    def _scatter(self, color: str, size: int, opacity: float = 1.0) -> gl.GLScatterPlotItem:
        item = gl.GLScatterPlotItem(pos=EMPTY, color=_rgba(color, opacity), size=size, pxMode=True)
        item.setGLOptions("translucent")
        self.addItem(item)
        return item

    def set_range(self, profile: RangeProfile) -> None:
        meters = profile.limit
        self.grid.setSize(2 * meters, 1.6 * meters, 1)
        self.grid.setSpacing(profile.ring_step, profile.ring_step, 1)
        self.grid.resetTransform()
        self.grid.translate(0, 0.45 * meters, 0)
        self.setCameraPosition(pos=QVector3D(0, 0.36 * meters, 0.08 * meters),
                               distance=1.75 * meters)

    def set_source(self, source: Source) -> None:
        self.source = source
        if self.scene is not None:
            self.set_scene(self.scene)

    def set_scene(self, scene: Scene) -> None:
        if self.scene is None or scene.range != self.scene.range:
            self.set_range(scene.range)
        self.scene = scene
        self.static.setData(pos=scene.lidar if self.source != Source.SONAR else EMPTY)
        self.sonar.setData(pos=scene.sonar if self.source != Source.LIDAR else EMPTY)
        self.glass.setData(pos=scene.glass if self.source == Source.HYBRID else EMPTY)
        self.absorber.setData(pos=scene.absorber if self.source == Source.HYBRID else EMPTY)
        targets = [marker.center for marker in scene.markers if marker.visible]
        self.targets.setData(pos=np.asarray(targets).reshape(-1, 3) if self.source != Source.SONAR else EMPTY)
        self.lidar_beam.setData(pos=self._edges(scene.cone) if self.source != Source.SONAR else EMPTY)
        self.sonar_beam.setData(pos=self._edges(scene.sonar_cone) if self.source != Source.LIDAR else EMPTY)

    @staticmethod
    def _edges(cone: np.ndarray) -> np.ndarray:
        if not len(cone):
            return EMPTY
        tip, rim = cone[0], cone[1:]
        sides = np.stack((np.broadcast_to(tip, rim.shape), rim), axis=1).reshape(-1, 3)
        ring = np.stack((rim, np.roll(rim, -1, axis=0)), axis=1).reshape(-1, 3)
        return np.vstack((sides, ring))

