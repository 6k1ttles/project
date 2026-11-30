from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from math import cos, radians

import numpy as np

from .geometry import Geometry, RADAR_HALF_SECTOR_DEG, RAYS, RangeProfile, Scan, YAW_TRIM_DEG
from .protocol import Flags, Frame

POSITIONS_PER_SIDE = 14
STEPS_PER_POSITION = 32
SECTOR_STEPS = POSITIONS_PER_SIDE * STEPS_PER_POSITION
POSITIONS = 2 * POSITIONS_PER_SIDE + 1
CALIBRATION_EDGE_BINS = 3
CALIBRATION_MAX_GAP_BINS = 4


def _slot(steps: int) -> int:
    return np.clip((steps + SECTOR_STEPS + STEPS_PER_POSITION // 2) // STEPS_PER_POSITION,
                   0, POSITIONS - 1).item()


def _direction_index(direction: int) -> int:
    return int(direction == 1)


class Background:
    def __init__(self) -> None:
        shape = (2, POSITIONS, 8, 8)
        self.depth = np.full(shape, np.nan)
        self.far_depth = np.full(shape, np.nan)
        self.far_votes = np.zeros(shape, dtype=np.uint8)
        self.yaw = np.full(shape[:2], np.nan)
        self.revision = 0

    def compare(self, frame: Frame, scan: Scan, profile: RangeProfile,
                *, table_plane: tuple[np.ndarray, np.ndarray] | None = None) -> tuple[np.ndarray, np.ndarray]:
        direction = _direction_index(frame.direction)
        slot = _slot(frame.steps)
        values = self.depth[direction]
        reference = values[slot]
        threshold = profile.detection_threshold(scan.depth)
        neighbors = [values[i] for i in (slot - 1, slot + 1) if 0 <= i < POSITIONS]
        missing = scan.valid & ~np.isfinite(reference)
        if len(neighbors) == 2:
            left, right = neighbors
            agree = missing & (np.abs(left - right) <= 1.5 * threshold)
            reference[agree] = ((left + right) / 2)[agree]
            missing &= ~agree
            if np.any(agree):
                self.revision += 1
        if np.any(missing):
            reference[missing] = scan.depth[missing]
            self.revision += 1
        if not np.isfinite(self.yaw[direction, slot]):
            self.yaw[direction, slot] = frame.yaw

        delta = scan.depth - reference
        near = scan.valid & (delta < -threshold)
        if table_plane is not None and np.any(near):
            normal, plane_point = table_plane
            observed = scan.points[near]
            measured_height = (observed - plane_point) @ normal
            beam_height = (observed - scan.origin) @ normal
            reference_height = (scan.origin - plane_point) @ normal + beam_height * reference[near] / scan.depth[near]
            on_table = (np.abs(measured_height) <= 0.007) & (np.abs(reference_height) <= 0.011)
            near[near] = ~on_table
        neighbor_match = np.any([np.abs(scan.depth - other) <= 0.85 * threshold
                                 for other in neighbors], axis=0)
        strong = near & ~neighbor_match

        far = scan.valid & (delta > threshold)
        candidate = self.far_depth[direction, slot]
        votes = self.far_votes[direction, slot]
        repeat = far & (np.abs(scan.depth - candidate) <= 2 * threshold)
        votes[scan.valid & ~far] = 0
        votes[far & ~repeat] = 1
        votes[repeat] = np.minimum(3, votes[repeat] + 1)
        candidate[far] = scan.depth[far]
        replace = far & (votes >= np.where(neighbor_match, 3, 2))
        if np.any(replace):
            reference[replace] += 0.58 * delta[replace]
            self.revision += 1
        return near, strong

    def reference_points(self, geometry: Geometry) -> np.ndarray:
        pieces = []
        for direction, slot in zip(*np.nonzero(np.isfinite(self.yaw))):
            yaw = self.yaw[direction, slot] + YAW_TRIM_DEG[1 if direction else -1]
            origin, head = geometry.lidar_pose(yaw, 0)
            depth = self.depth[direction, slot]
            valid = np.isfinite(depth)
            pieces.append(origin + (depth[valid, None] * RAYS[valid]) @ head.T)
        return np.vstack(pieces) if pieces else np.empty((0, 3))

    def contour(self, geometry: Geometry, profile: RangeProfile) -> np.ndarray:
        points = self.reference_points(geometry)
        if not len(points):
            return points
        radius = np.linalg.norm(points[:, :2], axis=1)
        yaw = np.degrees(np.arctan2(points[:, 0], points[:, 1]))
        inside = (np.abs(yaw) <= RADAR_HALF_SECTOR_DEG) & (radius <= profile.limit) & (points[:, 2] > 0.025)
        bearings = np.arange(-RADAR_HALF_SECTOR_DEG, RADAR_HALF_SECTOR_DEG + 1, 2)
        outline = np.full((len(bearings), 3), np.nan)
        for i, angle in enumerate(bearings):
            nearby = inside & (np.abs(yaw - angle) <= 1.25)
            if np.any(nearby):
                distance = np.percentile(radius[nearby], 45)
                outline[i] = (distance * np.sin(np.radians(angle)),
                              distance * np.cos(np.radians(angle)), 0)
        return outline


class RoomCalibration:
    def __init__(self, after_sweep: int | None = None) -> None:
        self.sweep = after_sweep
        self.background = Background()
        self.complete: set[int] = set()
        self.direction: int | None = None
        self.quality = np.full(POSITIONS, np.inf)
        self.positions_seen: set[int] = set()
        self.accepting = False

    def update(self, frame: Frame, scan: Scan | None) -> Background | None:
        if frame.sweep != self.sweep:
            self._end_pass()
            if len(self.complete) == 2:
                self.background.revision += 1
                return self.background
            self.sweep = frame.sweep
            self.accepting = bool(frame.flags & Flags.FULL_SWEEP) and frame.direction not in self.complete
            self.direction = frame.direction
            self.quality.fill(np.inf)
            self.positions_seen.clear()
        if not self.accepting:
            return None
        slot = _slot(frame.steps)
        self.positions_seen.add(slot)
        if scan is None or not np.any(scan.valid):
            return None
        index = (_direction_index(frame.direction), slot)
        distance_to_center = abs(frame.steps - (slot - POSITIONS_PER_SIDE) * STEPS_PER_POSITION)
        depth = self.background.depth[index]
        if distance_to_center <= self.quality[slot]:
            self.background.yaw[index] = frame.yaw
            self.quality[slot] = distance_to_center
            depth[scan.valid] = scan.depth[scan.valid]
        else:
            missing = scan.valid & ~np.isfinite(depth)
            depth[missing] = scan.depth[missing]
        return None

    def _end_pass(self) -> None:
        if not self.accepting or self.direction is None:
            return
        index = _direction_index(self.direction)
        covered = sorted(self.positions_seen)
        full_coverage = (
            bool(covered) and covered[0] <= CALIBRATION_EDGE_BINS
            and covered[-1] >= POSITIONS - 1 - CALIBRATION_EDGE_BINS
            and all(right - left <= CALIBRATION_MAX_GAP_BINS for left, right in zip(covered, covered[1:]))
        )
        if full_coverage and np.count_nonzero(np.isfinite(self.background.yaw[index])) >= 6:
            self.complete.add(self.direction)
        else:
            self.background.depth[index].fill(np.nan)
            self.background.yaw[index].fill(np.nan)


@dataclass(frozen=True, slots=True)
class Detection:
    center: np.ndarray
    strong: bool
    immediate: bool


def group_zones(near: np.ndarray, strong: np.ndarray, scan: Scan,
                profile: RangeProfile) -> list[Detection]:
    unvisited = set(zip(*np.nonzero(near)))
    detections = []
    while unvisited:
        first = min(unvisited)
        unvisited.remove(first)
        group = [first]
        stack = [first]
        while stack:
            r, c = stack.pop()
            for row in range(r - 1, r + 2):
                for col in range(c - 1, c + 2):
                    other = (row, col)
                    if other not in unvisited:
                        continue
                    gap = abs(scan.depth[r, c] - scan.depth[other])
                    if gap <= profile.cluster + 0.035 * min(scan.depth[r, c], scan.depth[other]):
                        unvisited.remove(other)
                        group.append(other)
                        stack.append(other)
        rows, cols = zip(*group)
        count = np.count_nonzero(strong[rows, cols])
        center = np.median(scan.points[rows, cols], axis=0)
        detections.append(Detection(center, count > 0, count >= 2))
    return detections


def merge_radar_detections(detections: list[Detection], origin: np.ndarray,
                           profile: RangeProfile) -> list[Detection]:
    """Merge returns from different heights within one horizontal footprint."""
    groups: list[list[Detection]] = []
    for detection in detections:
        xy = detection.center[:2]
        limit = profile.radar_cluster_radius(float(np.linalg.norm(xy - origin[:2])))
        for group in groups:
            if all(np.linalg.norm(xy - other.center[:2]) <= limit for other in group):
                group.append(detection)
                break
        else:
            groups.append([detection])
    return [Detection(np.median([d.center for d in group], axis=0),
                      any(d.strong for d in group), any(d.immediate for d in group))
            for group in groups]


@dataclass(slots=True)
class _Track:
    center: np.ndarray
    seen: float
    observations: deque[tuple[int, bool]] = field(default_factory=lambda: deque(maxlen=3))
    position_samples: deque[np.ndarray] = field(default_factory=lambda: deque(maxlen=7))
    path: deque[tuple[float, np.ndarray]] = field(default_factory=lambda: deque(maxlen=60))
    confirmed: bool = False
    cleared: bool = False
    clear_votes: int = 0


@dataclass(frozen=True, slots=True)
class Marker:
    center: np.ndarray
    seen: float
    visible: bool
    path: tuple[tuple[float, np.ndarray], ...]


class Tracker:
    def __init__(self) -> None:
        self._tracks: list[_Track] = []
        self._index = 0

    def update(self, detections: list[Detection], scan: Scan, profile: RangeProfile, now: float,
               *, near_radar: bool = False) -> None:
        self._index += 1
        self.prune(now, near_radar=near_radar)
        pairs = []
        for i, track in enumerate(self._tracks):
            if track.cleared:
                continue
            elapsed = now - track.seen
            for j, detection in enumerate(detections):
                offset = track.center - detection.center
                distance = float(np.linalg.norm(offset[:2] if near_radar else offset))
                reach = np.linalg.norm(detection.center - scan.origin)
                if near_radar:
                    limit = profile.radar_cluster_radius(reach) + min(0.022, 0.12 * elapsed)
                else:
                    limit = profile.cluster + 0.08 * reach + min(0.11, 0.45 * elapsed)
                if distance <= limit:
                    pairs.append((distance, i, j))
        updated: set[int] = set()
        used: set[int] = set()
        for _, i, j in sorted(pairs):
            if i not in updated and j not in used:
                self._observe(self._tracks[i], detections[j], now, near_radar)
                updated.add(i)
                used.add(j)

        returns = scan.radial[scan.valid]
        rays = (scan.points[scan.valid] - scan.origin) / returns[:, None]
        for i, track in enumerate(self._tracks):
            if i not in updated and track.confirmed and not track.cleared:
                heading = track.center - scan.origin
                distance = float(np.linalg.norm(heading))
                if distance > 0 and np.any((rays @ (heading / distance) >= cos(radians(3.3)))
                                           & (returns >= distance + profile.threshold)):
                    track.clear_votes += 1
                    track.cleared = track.clear_votes >= 2

        for j, detection in enumerate(detections):
            if j not in used:
                track = _Track(detection.center, now)
                self._observe(track, detection, now, near_radar)
                self._tracks.append(track)

    def _observe(self, track: _Track, detection: Detection, now: float, near_radar: bool) -> None:
        if near_radar:
            track.position_samples.append(detection.center.copy())
            track.center = np.median(np.asarray(track.position_samples), axis=0)
        else:
            track.center = 0.55 * detection.center + 0.45 * track.center
        track.seen = now
        track.clear_votes = 0
        track.observations.append((self._index, detection.strong))
        votes = [strong for frame, strong in track.observations if self._index - frame < 3]
        track.confirmed |= (detection.immediate and not near_radar) or (len(votes) >= 2 and any(votes))
        if track.confirmed:
            if near_radar and track.path:
                stamp, point = track.path[-1]
                if now - stamp <= 0.65 and np.linalg.norm(track.center[:2] - point[:2]) < 0.008:
                    return
            track.path.append((now, track.center))

    def prune(self, now: float, *, near_radar: bool = False) -> None:
        confirmed_age = 12 if near_radar else 5
        self._tracks = [track for track in self._tracks
                        if now - track.seen <= (confirmed_age if track.confirmed and not track.cleared
                                                else 3 if track.confirmed else 0.60)]
        for track in self._tracks:
            while track.path and now - track.path[0][0] > 3.0:
                track.path.popleft()

    def markers(self, now: float, *, near_radar: bool = False) -> tuple[Marker, ...]:
        self.prune(now, near_radar=near_radar)
        return tuple(Marker(track.center, track.seen,
                            not track.cleared and (not near_radar or now - track.seen <= 1.2), tuple(track.path))
                     for track in self._tracks if track.confirmed)

    def silence(self) -> None:
        self._tracks.clear()


def in_radar_sector(points: np.ndarray, profile: RangeProfile) -> np.ndarray:
    radius = np.linalg.norm(points[..., :2], axis=-1)
    bearing = np.degrees(np.arctan2(points[..., 0], points[..., 1]))
    return (radius <= profile.limit) & (np.abs(bearing) <= RADAR_HALF_SECTOR_DEG)

