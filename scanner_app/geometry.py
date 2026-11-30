from __future__ import annotations

from dataclasses import dataclass
from math import atan2, cos, floor, log10, radians, sin, tan

import numpy as np

from .protocol import Frame, SonarState

FLIP_VERTICAL = True
FLIP_HORIZONTAL = True
ACTIVE_ROWS = (1, 2, 3, 4, 5, 6)
FOV_DEG = 45.0
SONAR_HALF_ANGLE_DEG = 7.5
RADAR_HALF_SECTOR_DEG = 40
SONAR_OFFSET_M = (0.0, 0.0, 0.0)
LIDAR_OFFSET_M = (0.0, 0.0, 0.0225)
PIVOT_HEIGHT_M = 0.045
YAW_TRIM_DEG = {-1: 0.0, 1: 0.0}
SONAR_YAW_OFFSET_DEG = 0.0
SONAR_PITCH_OFFSET_DEG = 0.0
LIDAR_MIN_M = 0.02
LIDAR_MAX_M = 4.0


@dataclass(frozen=True, slots=True)
class RangeProfile:
    cm: int
    limit: float
    threshold: float
    voxel: float
    cluster: float
    ring_step: float
    rings: tuple[float, ...]
    glass_gap: float
    pitch_near: int
    pitch_far: int
    interval_near: float
    interval_far: float

    @classmethod
    def for_cm(cls, cm: int) -> RangeProfile:
        if not 30 <= cm <= 400:
            raise ValueError("Рабочая дальность вне 30–400 см")
        limit = cm / 100
        anchors = (0.30, 0.60, 1.20, 1.50, 3.00, 4.00)

        def scale(values: tuple[float, ...]) -> float:
            return float(np.interp(limit, anchors, values))

        ideal_step = limit / 3
        power = 10 ** floor(log10(ideal_step))
        step = min((power * n for n in (1, 2, 2.5, 5, 10)),
                   key=lambda candidate: abs(candidate - ideal_step))
        rings = [round(step * n, 5) for n in range(1, 1 + int((limit + 1e-6) / step))]
        if not rings or rings[-1] < limit - 1e-6:
            if rings and limit - rings[-1] < 0.13 * step:
                rings[-1] = limit
            else:
                rings.append(limit)
        if cm == 400:
            rings = [0.5, 1.0, 2.0, 3.0, 4.0]
        return cls(
            cm, limit,
            scale((0.018, 0.025, 0.044, 0.055, 0.10, 0.12)),
            scale((0.008, 0.010, 0.016, 0.020, 0.035, 0.040)),
            scale((0.018, 0.025, 0.037, 0.045, 0.065, 0.085)),
            step, tuple(rings),
            scale((0.045, 0.060, 0.090, 0.11, 0.16, 0.20)),
            round(2450 - 790 * (limit - 0.3) / 3.7),
            round(850 - 440 * (limit - 0.3) / 3.7),
            0.11 + 0.05 * (limit - 0.3) / 3.7,
            0.50 + 0.58 * (limit - 0.3) / 3.7,
        )

    def detection_threshold(self, depth: np.ndarray) -> np.ndarray:
        distance_fraction = np.clip(depth / self.limit, 0.0, 1.0)
        return self.threshold * (0.62 + 0.38 * distance_fraction)

    @property
    def step_radar(self) -> bool:
        return self.cm <= 60

    def radar_cluster_radius(self, distance: float) -> float:
        return self.cluster + 1.5 * (2 * HALF_SLOPE / 8) * distance

    def ping(self, distance: float) -> tuple[int, float]:
        fraction = max(0.0, min(1.0, distance / self.limit))
        frequency = round(self.pitch_near + fraction * (self.pitch_far - self.pitch_near))
        interval = self.interval_near + fraction * (self.interval_far - self.interval_near)
        return frequency, interval


@dataclass(frozen=True, slots=True)
class SonarReading:
    time_us: int
    state: SonarState
    origin: np.ndarray
    direction: np.ndarray
    yaw: float
    distance: float

    @property
    def point(self) -> np.ndarray:
        return self.origin + self.distance * self.direction


@dataclass(frozen=True, slots=True)
class Scan:
    depth: np.ndarray
    valid: np.ndarray
    points: np.ndarray
    radial: np.ndarray
    origin: np.ndarray
    cone: np.ndarray
    sonar: SonarReading | None


def _rotate_x(angle: float) -> np.ndarray:
    s, c = sin(radians(angle)), cos(radians(angle))
    return np.array(((1, 0, 0), (0, c, -s), (0, s, c)), dtype=float)


def _rotate_y(angle: float) -> np.ndarray:
    s, c = sin(radians(angle)), cos(radians(angle))
    return np.array(((c, 0, s), (0, 1, 0), (-s, 0, c)), dtype=float)


def _head_rotation(yaw: float, pitch: float) -> np.ndarray:
    s, c = sin(radians(yaw)), cos(radians(yaw))
    return np.array(((c, s, 0), (-s, c, 0), (0, 0, 1))) @ _rotate_x(pitch)


HALF_SLOPE = tan(radians(FOV_DEG / 2))
_slope = (np.arange(8) - 3.5) * (HALF_SLOPE / 4)
_x, _z = np.meshgrid(_slope, -_slope)
RAYS = np.stack((_x, np.ones((8, 8)), _z), axis=-1)
RADIAL_FACTOR = np.linalg.norm(RAYS, axis=-1)
_active = np.zeros((8, 8), dtype=bool)
_active[list(ACTIVE_ROWS)] = True
_top = HALF_SLOPE * (4 - min(ACTIVE_ROWS)) / 4
_bottom = HALF_SLOPE * (3 - max(ACTIVE_ROWS)) / 4
CONE_RAYS = np.array(((-HALF_SLOPE, 1, _top), (HALF_SLOPE, 1, _top),
                      (HALF_SLOPE, 1, _bottom), (-HALF_SLOPE, 1, _bottom)))
CONE_RAYS /= np.linalg.norm(CONE_RAYS, axis=1, keepdims=True)


class Geometry:
    def __init__(self) -> None:
        self.pitch = 0.0
        self.roll = 0.0
        self.base = np.eye(3)
        self.pivot = np.array((0., 0., PIVOT_HEIGHT_M))

    def set_level(self, pitch: float, roll: float) -> np.ndarray:
        previous = self.base
        self.pitch, self.roll = pitch, roll
        self.base = _rotate_y(roll) @ _rotate_x(pitch)
        return self.base @ previous.T

    def level_angles(self, normal: np.ndarray) -> tuple[float, float]:
        x, y, z = self.base.T @ normal
        return tuple(np.degrees((atan2(y, z), -atan2(x, np.hypot(y, z)))))

    def lidar_pose(self, yaw: float, pitch: float) -> tuple[np.ndarray, np.ndarray]:
        head = self.base @ _head_rotation(yaw, pitch)
        return self.pivot + head @ LIDAR_OFFSET_M, head

    def project(self, frame: Frame, limit: float) -> Scan:
        rows = slice(None, None, -1 if FLIP_VERTICAL else 1)
        columns = slice(None, None, -1 if FLIP_HORIZONTAL else 1)
        depth = frame.depth_mm[rows, columns] * 0.001
        status = frame.target_status[rows, columns]
        valid = (status == 5) & _active & (depth >= LIDAR_MIN_M) & (depth <= LIDAR_MAX_M)
        yaw = frame.yaw + YAW_TRIM_DEG[frame.direction]
        origin, head = self.lidar_pose(yaw, frame.pitch)
        lattice = RAYS @ head.T
        points = origin + depth[..., None] * lattice
        cone = np.vstack((origin, origin + limit * (CONE_RAYS @ head.T)))
        sonar = None
        if frame.sonar_us and frame.sonar_state in (SonarState.ECHO, SonarState.TIMEOUT):
            sonar_yaw = frame.sonar_yaw + YAW_TRIM_DEG[frame.direction] + SONAR_YAW_OFFSET_DEG
            sonar_head = self.base @ _head_rotation(sonar_yaw, frame.sonar_pitch + SONAR_PITCH_OFFSET_DEG)
            sonar = SonarReading(frame.sonar_us, frame.sonar_state,
                                 self.pivot + sonar_head @ SONAR_OFFSET_M, sonar_head[:, 1],
                                 sonar_yaw, frame.sonar_mm * 0.001)
        return Scan(depth, valid, points, depth * RADIAL_FACTOR, origin, cone, sonar)

