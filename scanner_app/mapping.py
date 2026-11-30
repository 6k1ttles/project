from __future__ import annotations

import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .geometry import RangeProfile, Scan

Cell = tuple[int, int, int]


def _ray_cells(start: np.ndarray, end: np.ndarray, size: float):
    """Traverse each voxel crossed by a segment, including the last one."""
    origin = start / size
    delta = end / size - origin
    cell = np.floor(origin).astype(int).tolist()
    target = np.floor(end / size).astype(int).tolist()
    side = np.sign(delta).astype(int).tolist()
    step = [abs(1 / axis) if axis else math.inf for axis in delta]
    t = [((cell[i] + (side[i] > 0) - origin[i]) / delta[i]) if side[i] else math.inf
         for i in range(3)]
    yield tuple(cell)
    while cell != target:
        axis = min((i for i in range(3) if cell[i] != target[i]), key=t.__getitem__)
        cell[axis] += side[axis]
        t[axis] += step[axis]
        yield tuple(cell)


@dataclass(slots=True)
class _Voxel:
    point: np.ndarray
    last_hit: int
    hits: int = 1
    misses: int = 0


class VoxelGrid:
    def __init__(self, profile: RangeProfile) -> None:
        self.profile = profile
        self._cells: dict[Cell, _Voxel] = {}
        self._frame = 0

    def _key(self, point: np.ndarray) -> Cell:
        return tuple(np.floor(point / self.profile.voxel).astype(int).tolist())

    def integrate(self, scan: Scan, foreground: np.ndarray, pivot: np.ndarray) -> None:
        self._frame += 1
        valid_points = scan.points[scan.valid]
        distances = scan.radial[scan.valid]
        size = self.profile.voxel
        edge = np.linalg.norm(valid_points - pivot, axis=1)
        inside = (distances <= self.profile.limit) & (edge <= self.profile.limit)
        targets = foreground[scan.valid]
        occupied = {self._key(point) for point in valid_points[inside]}

        free: set[Cell] = set()
        if self._cells:
            for point, distance in zip(valid_points, distances):
                guard = max(1.8 * size, 0.015 * distance, self.profile.threshold * 0.35)
                length = min(self.profile.limit, distance - guard)
                if length <= size:
                    continue
                end = scan.origin + (point - scan.origin) * (length / distance)
                free.update(key for key in _ray_cells(scan.origin, end, size) if key in self._cells)
        for key in free - occupied:
            cell = self._cells[key]
            cell.misses += 1
            if cell.misses >= (3 if cell.hits >= 2 else 2):
                del self._cells[key]

        hits: dict[Cell, list[np.ndarray]] = {}
        for point in valid_points[inside & ~targets]:
            hits.setdefault(self._key(point), []).append(point)
        for key, samples in hits.items():
            point = np.mean(samples, axis=0)
            if key in self._cells:
                cell = self._cells[key]
                cell.point = 0.66 * cell.point + 0.34 * point
                cell.last_hit = self._frame
                cell.hits = min(cell.hits + 1, 255)
                cell.misses = 0
            else:
                self._cells[key] = _Voxel(point, self._frame)
        if self._frame % 30 == 0:
            self._prune()

    def _prune(self) -> None:
        expired = [key for key, cell in self._cells.items()
                   if self._frame - cell.last_hit > 180 and cell.hits < 2]
        for key in expired:
            del self._cells[key]
        excess = len(self._cells) - 48000
        if excess > 0:
            oldest = sorted(self._cells, key=lambda key: (self._cells[key].hits >= 2,
                                                         self._cells[key].last_hit))
            for key in oldest[:excess]:
                del self._cells[key]

    def regrid(self, profile: RangeProfile, pivot: np.ndarray, rotation: np.ndarray | None = None) -> None:
        cells = self._cells
        self.profile = profile
        self._cells = {}
        for cell in cells.values():
            point = cell.point if rotation is None else pivot + rotation @ (cell.point - pivot)
            if np.linalg.norm(point - pivot) > profile.limit:
                continue
            key = self._key(point)
            previous = self._cells.get(key)
            if previous is None:
                self._cells[key] = _Voxel(point, cell.last_hit, cell.hits, cell.misses)
            else:
                previous.point = (previous.point * previous.hits + point * cell.hits) / (previous.hits + cell.hits)
                previous.hits = max(previous.hits, cell.hits)
                previous.misses = min(previous.misses, cell.misses)
                previous.last_hit = max(previous.last_hit, cell.last_hit)

    def points(self, *, confirmed: bool = False) -> np.ndarray:
        points = [cell.point for cell in self._cells.values() if not confirmed or cell.hits >= 2]
        return np.array(points, dtype=float).reshape(-1, 3)


def fit_plane(points: np.ndarray, tolerance: float, *, table: bool = False,
              minimum: int = 15) -> tuple[np.ndarray, np.ndarray] | None:
    if len(points) < minimum:
        return None
    rng = np.random.default_rng(42)
    subset = points[rng.choice(len(points), 1800, replace=False)] if len(points) > 1800 else points
    minimum_support = max(10, round(minimum * len(subset) / len(points)))
    best = None
    support = minimum_support - 1
    for _ in range(52):
        a, b, c = subset[rng.choice(len(subset), 3, replace=False)]
        n = np.cross(b - a, c - a)
        magnitude = np.linalg.norm(n)
        if magnitude < tolerance ** 2:
            continue
        n /= magnitude
        if table and abs(n[2]) < 0.94:
            continue
        count = np.count_nonzero(np.abs((subset - a) @ n) <= tolerance)
        if count > support:
            support, best = count, (n, a)
            if count > 0.83 * len(subset):
                break
    if best is None:
        return None
    n, point = best
    matches = points[np.abs((points - point) @ n) <= tolerance]
    if len(matches) < minimum:
        return None
    center = np.mean(matches, axis=0)
    _, extents, axes = np.linalg.svd(matches - center, full_matrices=False)
    normal = axes[-1]
    if extents[1] < 1.6 * tolerance * math.sqrt(len(matches)) or (table and abs(normal[2]) < 0.94):
        return None
    return (normal if normal[2] >= 0 else -normal), center


def smooth_planes(points: np.ndarray, voxel: float, trusted_points: np.ndarray | None = None) -> np.ndarray:
    fit_data = points if trusted_points is None else trusted_points
    remaining = fit_data
    planes = []
    tolerance = 1.05 * voxel
    for _ in range(4):
        fit = fit_plane(remaining, tolerance, minimum=max(18, len(fit_data) // 18))
        if fit is None:
            break
        normal, center = fit
        inliers = np.abs((remaining - center) @ normal) <= tolerance
        if np.count_nonzero(inliers) < 15:
            break
        surface = remaining[inliers]
        planes.append((normal, center, surface.min(axis=0), surface.max(axis=0)))
        remaining = remaining[~inliers]
    if not planes:
        return points
    offsets = np.zeros_like(points)
    count = np.zeros(len(points), dtype=int)
    for normal, center, low, high in planes:
        projection = (points - center) @ normal
        good = (np.abs(projection) < tolerance) & np.all((points >= low - 2 * voxel)
                                                        & (points <= high + 2 * voxel), axis=1)
        offsets[good] += 0.68 * projection[good, None] * normal
        count[good] += 1
    result = points.copy()
    unambiguous = count == 1
    result[unambiguous] -= offsets[unambiguous]
    return result


def save_ply(path: Path, points: np.ndarray) -> None:
    if not len(points):
        raise ValueError("Пока нет подтверждённых точек 3D-карты.")
    temp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="ascii", newline="\n",
                                         dir=path.parent, suffix=".tmp", delete=False) as stream:
            temp = Path(stream.name)
            stream.write(f"ply\nformat ascii 1.0\ncomment XYZ in metres\nelement vertex {len(points)}\n"
                         "property float x\nproperty float y\nproperty float z\n"
                         "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
            np.savetxt(stream, points, fmt="%.5f %.5f %.5f 82 216 190")
        os.replace(temp, path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)

