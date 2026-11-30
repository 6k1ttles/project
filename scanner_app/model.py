from __future__ import annotations

from dataclasses import dataclass
from math import cos, radians, tan
from pathlib import Path

import numpy as np

from .detection import (
    Background, Marker, RoomCalibration, Tracker, group_zones, in_radar_sector, merge_radar_detections,
)
from .geometry import Geometry, RangeProfile, Scan, SONAR_HALF_ANGLE_DEG, SonarReading
from .mapping import VoxelGrid, fit_plane, save_ply, smooth_planes
from .protocol import Flags, Frame, Mode, SonarState

EMPTY = np.empty((0, 3))


@dataclass(slots=True)
class _Observation:
    point: np.ndarray
    time: float
    count: int = 1


class Fusion:
    def __init__(self) -> None:
        self.echoes: dict[tuple[int, int], _Observation] = {}
        self.labels: dict[tuple[tuple[int, int], bool], _Observation] = {}
        self.last_echo_us = 0
        self.last_fused_us = 0
        self.last_clear: dict[tuple[int, int], int] = {}

    def update(self, frame: Frame, scan: Scan, profile: RangeProfile, now: float,
               *, lidar_foreground: np.ndarray | None = None) -> None:
        sonar = scan.sonar
        if sonar is None:
            return
        key = (round(frame.sonar_pitch / 2), round(sonar.yaw / 3.0))
        if sonar.time_us > self.last_echo_us:
            self.last_echo_us = sonar.time_us
            if sonar.state == SonarState.ECHO:
                self.echoes[key] = _Observation(sonar.point, now)
            else:
                self.echoes.pop(key, None)
        if sonar.state == SonarState.TIMEOUT and lidar_foreground is None:
            return
        if (sonar.time_us <= self.last_fused_us or not frame.pose_valid
                or not (frame.flags & Flags.SONAR_SAME_SWEEP)
                or abs(sonar.time_us - frame.time_us) > 48000
                or abs(frame.yaw - frame.sonar_yaw) > 1.85
                or abs(frame.pitch - frame.sonar_pitch) > 0.5):
            return
        self.last_fused_us = sonar.time_us
        center_valid = scan.valid[2:6, 2:6]
        center_points = scan.points[2:6, 2:6][center_valid]
        relative = center_points - sonar.origin
        distances = np.linalg.norm(relative, axis=1)
        if not len(distances):
            return
        if sonar.state == SonarState.ECHO:
            nearest = float(distances.min())
            if np.all(center_valid) and nearest > sonar.distance + profile.glass_gap:
                self._confirm(key, True, sonar.point, sonar.distance, profile, now)
                return
            if abs(nearest - sonar.distance) <= profile.glass_gap:
                self._clear_glass(key)
            self.labels.pop((key, False), None)
        else:
            self._clear_glass(key)
            aimed = (relative @ sonar.direction >= distances * cos(radians(SONAR_HALF_ANGLE_DEG)))
            aimed &= distances <= min(profile.limit, 4.5)
            center_foreground = lidar_foreground[2:6, 2:6][center_valid]
            aimed &= center_foreground
            if np.any(aimed):
                i = np.argmin(np.where(aimed, distances, np.inf))
                self._confirm(key, False, center_points[i], distances[i], profile, now)

    def _clear_glass(self, key: tuple[int, int]) -> None:
        label = (key, True)
        if label in self.labels:
            votes = self.last_clear.get(key, 0) + 1
            if votes >= 2:
                self.labels.pop(label)
                self.last_clear.pop(key, None)
            else:
                self.last_clear[key] = votes

    def _confirm(self, key: tuple[int, int], glass: bool, point: np.ndarray, distance: float,
                 profile: RangeProfile, now: float) -> None:
        self.last_clear.pop(key, None)
        old_key = min(
            (k for k in self.labels if k[1] == glass and k[0][0] == key[0] and abs(k[0][1] - key[1]) <= 1),
            key=lambda k: np.linalg.norm(self.labels[k].point - point),
            default=None,
        )
        label = (key, glass)
        limit = 2 * profile.cluster + 0.08 * distance
        if old_key is not None:
            old = self.labels[old_key]
            if now - old.time <= 12 and np.linalg.norm(old.point - point) < limit:
                self.labels.pop(old_key)
                self.labels[label] = _Observation(0.50 * old.point + 0.50 * point, now, 2)
                return
        self.labels[label] = _Observation(point, now)

    def points(self, now: float, max_age: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        self.echoes = {key: value for key, value in self.echoes.items() if now - value.time <= max_age}
        self.labels = {key: value for key, value in self.labels.items() if now - value.time <= max_age}
        self.last_clear = {key: votes for key, votes in self.last_clear.items() if (key, True) in self.labels}
        glass = [value.point for (_, glass), value in self.labels.items() if glass and value.count >= 2]
        absorber = [value.point for (_, glass), value in self.labels.items() if not glass and value.count >= 2]
        return (_xyz([value.point for value in self.echoes.values()]), _xyz(glass), _xyz(absorber))


def _xyz(points: list[np.ndarray]) -> np.ndarray:
    return np.array(points).reshape(-1, 3) if points else EMPTY


def _sonar_cone(sonar: SonarReading | None, limit: float) -> np.ndarray:
    if sonar is None:
        return EMPTY
    right = np.cross(sonar.direction, (0, 0, 1))
    right /= np.linalg.norm(right)
    up = np.cross(right, sonar.direction)
    angles = np.linspace(0, 2 * np.pi, 17)[:-1]
    edge = sonar.origin + limit * sonar.direction + limit * tan(radians(SONAR_HALF_ANGLE_DEG)) * (
        np.cos(angles[:, None]) * right + np.sin(angles[:, None]) * up)
    return np.vstack((sonar.origin, edge))


@dataclass(frozen=True, slots=True)
class Scene:
    mode: Mode
    range: RangeProfile
    yaw: float | None
    direction: int
    calibration_passes: int | None
    lidar_status: str
    outline: np.ndarray
    lidar: np.ndarray
    confirmed_voxels: int
    sonar: np.ndarray
    glass: np.ndarray
    absorber: np.ndarray
    cone: np.ndarray
    sonar_cone: np.ndarray
    markers: tuple[Marker, ...]
    ping_distance: float | None


class ScannerModel:
    def __init__(self) -> None:
        self.geometry = Geometry()
        self.mode = Mode.RADAR
        self.profiles = {Mode.RADAR: RangeProfile.for_cm(400), Mode.SCAN3D: RangeProfile.for_cm(400)}
        self.new_session()

    @property
    def profile(self) -> RangeProfile:
        return self.profiles[self.mode]

    @property
    def near_radar(self) -> bool:
        return self.mode == Mode.RADAR and self.profile.step_radar

    def new_session(self) -> None:
        self.background = Background()
        self.calibration: RoomCalibration | None = RoomCalibration()
        self.scan_background: dict[int, Background] = {}
        self.voxels = VoxelGrid(self.profiles[Mode.SCAN3D])
        self.tracker = Tracker()
        self.fusion = Fusion()
        self._outline = EMPTY
        self._surfaces = EMPTY
        self._outline_revision = -1
        self._outline_at = 0.0
        self._surface_at = 0.0
        self._surfaces_dirty = True
        self._confirmed_count = 0
        self._last_sweep: int | None = None
        self._yaw: float | None = None
        self._direction = 1
        self._sampled_at = 0.0
        self._last_scan: Scan | None = None
        self._last_good: Scan | None = None
        self._good_at = 0.0
        self._step_radar = False
        self._table_plane: tuple[np.ndarray, np.ndarray] | None = None

    def select_mode(self, mode: Mode) -> None:
        if mode == self.mode:
            return
        self.mode = mode
        self.lose_live_data()

    def lose_live_data(self) -> None:
        self._yaw = None
        self._last_sweep = None
        self._last_scan = None
        self._last_good = None
        self._step_radar = False
        self.tracker.silence()
        self.fusion = Fusion()
        if self.calibration is not None:
            self.calibration = RoomCalibration()

    def set_range(self, cm: int) -> None:
        if cm == self.profile.cm:
            return
        self.profiles[self.mode] = RangeProfile.for_cm(cm)
        self.fusion = Fusion()
        self.tracker.silence()
        if self.mode == Mode.SCAN3D:
            self.voxels.regrid(self.profile, self.geometry.pivot)
            self._surfaces_dirty = True
            self._surface_at = 0
        else:
            self._outline_revision = -1
            self._outline_at = 0

    def remember_room(self) -> None:
        self.calibration = RoomCalibration(self._last_sweep)
        self.tracker.silence()

    def clear_3d(self) -> None:
        self.voxels = VoxelGrid(self.profiles[Mode.SCAN3D])
        self.scan_background.clear()
        self._surfaces = EMPTY
        self._surfaces_dirty = True
        self._surface_at = 0
        self._confirmed_count = 0
        if self.mode == Mode.SCAN3D:
            self.tracker.silence()
            self.fusion = Fusion()
            self._last_good = None

    def set_level(self, pitch: float, roll: float) -> None:
        rotation = self.geometry.set_level(pitch, roll)
        self.voxels.regrid(self.voxels.profile, self.geometry.pivot, rotation)
        self._surfaces_dirty = True
        self._surface_at = 0
        self._outline_revision = -1
        self._outline_at = 0
        self._last_scan = None
        self._last_good = None
        self.tracker.silence()
        self.fusion = Fusion()
        self._update_radar_table()

    def _update_radar_table(self) -> None:
        points = self.background.reference_points(self.geometry)
        close = (np.linalg.norm(points[:, :2], axis=1) <= 0.65) & (np.abs(points[:, 2]) <= 0.025)
        self._table_plane = fit_plane(points[close], 0.006, table=True, minimum=18)

    def align_table(self) -> tuple[float, float]:
        points = np.vstack((self.voxels.points(confirmed=True),
                            self.background.reference_points(self.geometry)))
        radial = np.linalg.norm(points[:, :2], axis=1)
        near_table = (radial < 1.4) & (np.abs(points[:, 2]) < 0.035 + 0.09 * radial)
        fit = fit_plane(points[near_table], 0.013, table=True)
        if fit is None:
            raise ValueError("Стол ещё не виден на нескольких проходах. Можно задать наклон и крен вручную.")
        angles = self.geometry.level_angles(fit[0])
        if max(map(abs, angles)) > 15:
            raise ValueError("Плоскость вне допустимой поправки ±15°. Проверьте положение основания.")
        return tuple(round(angle, 2) for angle in angles)

    def ingest(self, frame: Frame, now: float) -> None:
        self._yaw, self._direction = frame.yaw, frame.direction
        self._last_sweep, self._sampled_at = frame.sweep, now
        self._step_radar = bool(frame.flags & Flags.STEP_RADAR)
        scan = self.geometry.project(frame, self.profile.limit)
        self._last_scan = scan
        if self.mode == Mode.RADAR and self.calibration is not None:
            learned = self.calibration.update(frame, scan if frame.pose_valid else None)
            if learned is not None:
                self.background = learned
                self.calibration = None
                self._outline_revision = -1
                self._update_radar_table()
        if not frame.pose_valid:
            self.fusion.update(frame, scan, self.profile, now)
            return
        self._last_good, self._good_at = scan, now
        if self.mode == Mode.RADAR:
            if self.calibration is not None:
                self.fusion.update(frame, scan, self.profile, now)
                return
            foreground, strong = self.background.compare(
                frame, scan, self.profile, table_plane=self._table_plane if self.near_radar else None)
        else:
            pitch = round(frame.pitch * 100)
            background = self.scan_background.get(pitch)
            if background is None:
                background = self.scan_background[pitch] = Background()
            foreground, strong = background.compare(frame, scan, self.profile)
            self.voxels.integrate(scan, foreground, self.geometry.pivot)
            self._surfaces_dirty = True
        self.fusion.update(frame, scan, self.profile, now, lidar_foreground=foreground)
        inside = (scan.radial <= self.profile.limit) & self._in_range(scan.points)
        detections = group_zones(foreground & inside, strong, scan, self.profile)
        if self.near_radar and detections:
            detections = merge_radar_detections(detections, scan.origin, self.profile)
        self.tracker.update(detections, scan, self.profile, now, near_radar=self.near_radar)

    def _in_range(self, points: np.ndarray) -> np.ndarray:
        if self.mode == Mode.RADAR:
            return in_radar_sector(points, self.profile)
        return np.linalg.norm(points - self.geometry.pivot, axis=-1) <= self.profile.limit

    def _filter_points(self, points: np.ndarray) -> np.ndarray:
        return points[self._in_range(points)] if len(points) else EMPTY

    def snapshot(self, now: float) -> Scene:
        profile = self.profile
        calibration = None
        if self.mode == Mode.RADAR:
            if self.calibration is not None:
                calibration = len(self.calibration.complete)
            if (self.background.revision != self._outline_revision
                    and now - self._outline_at > 0.22):
                self._outline = self.background.contour(self.geometry, profile)
                self._outline_revision = self.background.revision
                self._outline_at = now
            scan = self._last_good
            lidar = (self._filter_points(scan.points[scan.valid & (scan.radial <= profile.limit)])
                     if scan is not None and now - self._good_at < 0.45 else EMPTY)
            outline = self._outline
        else:
            outline = EMPTY
            if self._surfaces_dirty and now - self._surface_at > 0.32:
                points, trusted = self.voxels.points(), self.voxels.points(confirmed=True)
                self._surfaces = self._filter_points(smooth_planes(points, profile.voxel, trusted))
                self._confirmed_count = len(trusted)
                self._surface_at = now
                self._surfaces_dirty = False
            lidar = self._surfaces
        sonar, glass, absorber = self.fusion.points(now, 5.0 if self.mode == Mode.RADAR else 18.0)
        scan = self._last_scan
        live = scan is not None and now - self._sampled_at < 0.6
        lidar_status = "Лидар · ожидание кадров"
        cone = EMPTY
        sonar_cone = EMPTY
        if live:
            zones = np.count_nonzero(scan.valid)
            lidar_status = f"Лидар · {zones} зон со статусом 5"
            if self._last_good is None or now - self._good_at >= 0.6:
                lidar_status += " · ожидание угла"
            elif zones and not np.any(scan.valid & (scan.radial <= profile.limit) & self._in_range(scan.points)):
                lidar_status += " · вне диапазона"
            if self._step_radar:
                lidar_status += " · съёмка с остановкой"
            origin = scan.cone[0]
            vectors = scan.cone[1:] - origin
            vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
            cone = np.vstack((origin, origin + profile.limit * vectors))
            sonar_cone = _sonar_cone(scan.sonar, profile.limit)
        markers = tuple(marker for marker in self.tracker.markers(now, near_radar=self.near_radar)
                        if self._in_range(marker.center))
        nearest = min((float(np.linalg.norm(marker.center[:2])) for marker in markers
                       if marker.visible and now - marker.seen < (0.50 if self.near_radar else 0.32)), default=None)
        return Scene(self.mode, profile, self._yaw if live else None, self._direction,
                     calibration, lidar_status, outline, lidar, self._confirmed_count, self._filter_points(sonar),
                     self._filter_points(glass), self._filter_points(absorber),
                     cone, sonar_cone, markers, nearest)

    def export(self, path: Path) -> int:
        points = smooth_planes(self.voxels.points(confirmed=True), self.voxels.profile.voxel)
        points = points[np.linalg.norm(points - self.geometry.pivot, axis=1) <= self.voxels.profile.limit]
        save_ply(path, points)
        return len(points)

