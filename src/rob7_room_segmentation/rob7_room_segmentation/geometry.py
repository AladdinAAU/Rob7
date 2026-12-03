"""Shared live/offline segmentation and bounded scan evidence. ROS-independent; original project implementation, not native SysNav."""

from collections import OrderedDict
from dataclasses import dataclass
import heapq
import math
import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment


def disk(radius):
    y, x = np.ogrid[-radius:radius+1, -radius:radius+1]
    return x*x + y*y <= radius*radius

def split_regions(domain, resolution, neck_radius_m=.45, min_core_m2=1.5):
    """Eroded interior seeds + wall-constrained geodesic expansion.

    Small disconnected regions remain unassigned, not attached across unknown
    space. Narrow passages can be room boundaries or corridors; no semantic
    assertion follows from this geometric operation.
    """
    clearance = ndi.distance_transform_edt(domain) * resolution
    cores, count = ndi.label(domain & (clearance > neck_radius_m))
    sizes = np.bincount(cores.ravel())
    kept = [i for i in range(1, count+1) if sizes[i] * resolution**2 >= min_core_m2]
    labels = np.zeros(domain.shape, np.int32)
    distance = np.full(domain.shape, np.inf)
    frontier = []
    for number, original in enumerate(kept, 1):
        seed = cores == original
        labels[seed], distance[seed] = number, 0
        edge = seed & ~ndi.binary_erosion(seed)
        for row, col in np.argwhere(edge):
            heapq.heappush(frontier, (0., number, int(row), int(col)))
    h, w = domain.shape
    neighbours = [(dy, dx, math.hypot(dx, dy)) for dy, dx in
                  [(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1)]]
    while frontier:
        cost, number, row, col = heapq.heappop(frontier)
        if cost > distance[row, col] + 1e-8:
            continue
        for dy, dx, step in neighbours:
            y, x = row+dy, col+dx
            if not (0 <= y < h and 0 <= x < w and domain[y, x]):
                continue
            # Forbid diagonal movement across wall corners.
            if dy and dx and (not domain[row, x] or not domain[y, col]):
                continue
            new_cost = cost + step
            if new_cost + 1e-8 < distance[y, x]:
                distance[y, x], labels[y, x] = new_cost, number
                heapq.heappush(frontier, (new_cost, number, y, x))
    return labels, dict(seed_count=len(kept), neck_radius_m=neck_radius_m,
                        min_core_m2=min_core_m2, unassigned_cells=int((domain & (labels == 0)).sum()))


@dataclass
class Settings:
    """Thresholds for room segmentation (scan support, height bins, floor level)."""
    min_scan_support: int = 2
    min_height_bins: int = 10
    floor_z: float = 0.0
    wall_min_above_floor: float = 0.85
    wall_max_above_floor: float = 2.05
    support_window_m: float = 0.15
    wall_close_m: float = 0.10
    wall_dilate_m: float = 0.05
    footprint_close_m: float = 0.15
    max_hole_m2: float = 1.0
    envelope_close_m: float = 0.60
    min_domain_m2: float = 2.0
    neck_radius_m: float = 0.45
    min_core_m2: float = 1.5

    def validate(self, dz):
        values = vars(self)
        if any(not math.isfinite(float(v)) for v in values.values()):
            raise ValueError("all settings must be finite")
        if (
            self.min_scan_support < 1
            or self.min_height_bins < 1
            or self.wall_max_above_floor <= self.wall_min_above_floor
        ):
            raise ValueError("invalid support or height band")
        if (
            self.min_height_bins
            > math.ceil((self.wall_max_above_floor - self.wall_min_above_floor) / dz)
            + 1
        ):
            raise ValueError("min_height_bins exceeds the height band")
        for k, v in values.items():
            if k != "floor_z" and v < 0:
                raise ValueError(k + " must be nonnegative")


def morph(mask, metres, resolution, operation):
    # Tolerate float32 OccupancyGrid resolution when converting physical radii.
    radius = int(round(metres / resolution))
    if not radius:
        return mask.copy()
    # Preserve walls at a cropped map edge instead of eroding them out of view.
    padded = np.pad(mask, radius, constant_values=False)
    return operation(padded, structure=disk(radius))[radius:-radius, radius:-radius]


def segment(hits, observed, occupied, resolution, zmin, dz, settings):
    """Label rooms from the LiDAR height evidence, observed cells and occupied cells; grids must match in shape."""
    settings.validate(dz)
    if hits.shape[:2] != observed.shape or occupied.shape != observed.shape:
        raise ValueError("map and height grid shapes differ")
    footprint = morph(
        observed, settings.footprint_close_m, resolution, ndi.binary_closing
    )
    holes, _ = ndi.label(ndi.binary_fill_holes(footprint) & ~footprint)
    sizes = np.bincount(holes.ravel())
    footprint |= (holes != 0) & (sizes[holes] * resolution**2 <= settings.max_hole_m2)
    envelope = ndi.binary_fill_holes(
        morph(occupied, settings.envelope_close_m, resolution, ndi.binary_closing)
    )
    components, _ = ndi.label(envelope)
    sizes = np.bincount(components.ravel())
    sizes[0] = 0
    if sizes.max() == 0:
        return np.zeros(observed.shape, np.int32), np.zeros(observed.shape, bool)
    footprint &= components == sizes.argmax()
    z = zmin + (np.arange(hits.shape[2]) + 0.5) * dz
    band = (z >= settings.floor_z + settings.wall_min_above_floor) & (
        z <= settings.floor_z + settings.wall_max_above_floor
    )
    supported = hits >= settings.min_scan_support
    window = max(1, int(round(settings.support_window_m / resolution)))
    window += 1 - window % 2
    histogram = ndi.maximum_filter(supported, size=(window, window, 1))[:, :, band].sum(
        axis=2
    )
    walls = histogram >= settings.min_height_bins
    walls = morph(walls, settings.wall_close_m, resolution, ndi.binary_closing)
    walls = morph(walls, settings.wall_dilate_m, resolution, ndi.binary_dilation)
    domain = footprint & ~walls
    comp, _ = ndi.label(domain)
    sizes = np.bincount(comp.ravel())
    domain &= sizes[comp] * resolution**2 >= settings.min_domain_m2
    labels, _ = split_regions(
        domain, resolution, settings.neck_radius_m, settings.min_core_m2
    )
    return labels, walls


class Evidence:
    """LRU-bounded sparse voxels. At most one vote per voxel per accepted scan."""

    def __init__(self, xy=0.05, dz=0.1, max_voxels=250000, zmin=-3.0, zmax=5.0):
        if xy <= 0 or dz <= 0 or max_voxels < 1 or zmax <= zmin:
            raise ValueError("invalid voxel limits")
        self.xy, self.dz, self.limit, self.zmin, self.zmax = (
            xy,
            dz,
            max_voxels,
            zmin,
            zmax,
        )
        self.cells = OrderedDict()
        self.evictions = 0
        self.scans = 0

    def integrate(self, points):
        """Add a point cloud to the height-bin evidence, ignoring non-finite points and points outside the z range."""
        valid = (
            np.isfinite(points[:, :3]).all(axis=1)
            & (points[:, 2] >= self.zmin)
            & (points[:, 2] < self.zmax)
        )
        p = points[valid, :3]
        indices = np.floor(p / np.array([self.xy, self.xy, self.dz])).astype(np.int64)
        for key in map(tuple, np.unique(indices, axis=0)):
            votes = self.cells.pop(key, 0)
            self.cells[key] = min(votes + 1, 65535)
            if len(self.cells) > self.limit:
                self.cells.popitem(last=False)
                self.evictions += 1
        self.scans += 1

    def raster(self, shape, resolution, origin, yaw, max_cells=30000000):
        """Build the evidence grid for a map shape; refuses grids over max_cells."""
        h, w = shape
        nz = int(math.ceil((self.zmax - self.zmin) / self.dz))
        if h * w * nz > max_cells:
            raise ValueError(
                "height raster exceeds max_height_cells; reduce map size or vertical range"
            )
        hits = np.zeros((h, w, nz), np.uint16)
        if not self.cells:
            return hits
        keys = np.asarray(list(self.cells), float)
        votes = np.asarray(list(self.cells.values()), np.uint16)
        xyz = (keys + 0.5) * [self.xy, self.xy, self.dz]
        c, s = math.cos(yaw), math.sin(yaw)
        delta = xyz[:, :2] - origin
        local = delta @ np.array([[c, -s], [s, c]])
        x = np.floor(local[:, 0] / resolution).astype(int)
        y = h - 1 - np.floor(local[:, 1] / resolution).astype(int)
        z = np.floor((xyz[:, 2] - self.zmin) / self.dz).astype(int)
        ok = (x >= 0) & (x < w) & (y >= 0) & (y < h) & (z >= 0) & (z < nz)
        np.maximum.at(hits, (y[ok], x[ok], z[ok]), votes[ok])
        return hits


class Tracker:
    """Overlap IDs are proposals; confirmation does not prove room correctness."""

    def __init__(self, min_iou=0.3, confirm_updates=3, ghost_updates=10):
        # ghost_updates: a room missing from the segmentation keeps its ID (and cells) this many updates, so a
        # flicker or brief merge does not retire it and orphan its semantic name; 0 gives the old behaviour.
        self.ghost_updates = ghost_updates
        self.absent = {}
        self.old = None
        self.next_id = 1
        self.streak = {}
        self.threshold = min_iou
        self.confirm = confirm_updates
        self.grid = None

    def aligned_previous(self, shape, grid):
        """Translate old cell IDs exactly; never resample labels or guess rotations."""
        if self.old is None:
            return None
        if grid is None:
            if self.grid is not None:
                raise ValueError(
                    "grid metadata cannot be omitted after map-coordinate tracking"
                )
            return self.old if self.old.shape == shape else None
        if self.grid is None:
            return None
        resolution, ox, oy, yaw = grid
        old_resolution, old_x, old_y, old_yaw = self.grid
        if not math.isclose(resolution, old_resolution, rel_tol=1e-8, abs_tol=1e-10):
            return None
        angle = math.atan2(math.sin(yaw - old_yaw), math.cos(yaw - old_yaw))
        if abs(angle) > 1e-8:
            return None
        c, s = math.cos(old_yaw), math.sin(old_yaw)
        dx, dy = ox - old_x, oy - old_y
        shift = np.array([c * dx + s * dy, -s * dx + c * dy]) / old_resolution
        cells = np.rint(shift).astype(int)
        if not np.allclose(shift, cells, atol=1e-5, rtol=0):
            return None
        old_h, old_w = self.old.shape
        new_h, new_w = shape
        row_offset = new_h - old_h + int(cells[1])
        col_offset = -int(cells[0])
        top, left = max(0, -row_offset), max(0, -col_offset)
        bottom, right = min(old_h, new_h - row_offset), min(old_w, new_w - col_offset)
        aligned = np.zeros(shape, np.int32)
        if top < bottom and left < right:
            aligned[
                top + row_offset : bottom + row_offset,
                left + col_offset : right + col_offset,
            ] = self.old[top:bottom, left:right]
        return aligned

    def update(self, labels, resolution=None, origin=None, yaw=0.0):
        grid = None
        if resolution is not None:
            if (
                origin is None
                or len(origin) != 2
                or not all(math.isfinite(v) for v in [resolution, *origin, yaw])
                or resolution <= 0
            ):
                raise ValueError("invalid tracking grid")
            grid = (resolution, *origin, yaw)
        old = self.aligned_previous(labels.shape, grid)
        current = [int(i) for i in np.unique(labels) if i]
        mapping = {}
        previous = [] if old is None else [int(i) for i in np.unique(old) if i]
        if old is not None and previous and current:
            score = np.zeros((len(previous), len(current)))
            for a, i in enumerate(previous):
                for b, j in enumerate(current):
                    x, y = old == i, labels == j
                    score[a, b] = np.count_nonzero(x & y) / max(
                        1, np.count_nonzero(x | y)
                    )
            rows, cols = linear_sum_assignment(-score)
            for a, b in zip(rows, cols):
                if score[a, b] >= self.threshold:
                    mapping[current[b]] = previous[a]
        output = np.zeros(labels.shape, np.int32)
        streak = {}
        for i in current:
            identity = mapping.get(i)
            if identity is None:
                identity = self.next_id
                self.next_id += 1
            output[labels == i] = identity
            streak[identity] = self.streak.get(identity, 0) + 1
        memory, absent = output.copy(), {}
        if old is not None:
            for i in previous:
                n = self.absent.get(i, 0) + 1
                if i not in streak and n <= self.ghost_updates:
                    absent[i] = n
                    memory[(old == i) & (memory == 0)] = i
        self.absent = absent
        self.old = memory
        self.streak = streak
        self.grid = grid
        return output, {
            i: ("repeated_proposal" if n >= self.confirm else "provisional")
            for i, n in streak.items()
        }
