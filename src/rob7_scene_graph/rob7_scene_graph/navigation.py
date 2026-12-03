"""Code-owned approach poses for measured targets; unknown cells are never traversable."""

import math
import numpy as np


def approach_pose(target, cells, resolution, origin, *, stand_off=1.0, clearance=0.4, max_stand_off=None):
    cells = np.asarray(cells)
    if cells.ndim != 2 or resolution <= 0 or stand_off <= clearance or clearance <= 0:
        raise ValueError("invalid approach geometry")
    if len(target) < 2 or not all(math.isfinite(v) for v in target[:2]):
        raise ValueError("target must have finite measured XY")
    ox, oy, yaw = origin
    c, s = math.cos(yaw), math.sin(yaw)
    radius = math.ceil(clearance / resolution)
    # max_stand_off: for remembered (not currently seen) targets, accept the nearest known-free ring out to this distance
    rings = [stand_off] + ([stand_off + 0.5 * k for k in range(1, int((max_stand_off - stand_off) / 0.5) + 1)] if max_stand_off else [])
    for ring, i in ((r, i) for r in rings for i in range(32)):
        angle = 2 * math.pi * i / 32
        x, y = target[0] + ring * math.cos(angle), target[
            1
        ] + ring * math.sin(angle)
        dx, dy = x - ox, y - oy
        col = math.floor((c * dx + s * dy) / resolution)
        row = math.floor((-s * dx + c * dy) / resolution)
        if (
            row - radius < 0
            or col - radius < 0
            or row + radius >= cells.shape[0]
            or col + radius >= cells.shape[1]
        ):
            continue
        # Square footprint bounds conservatively include the circular robot footprint.
        patch = cells[row - radius : row + radius + 1, col - radius : col + radius + 1]
        if np.all((patch >= 0) & (patch < 50)):
            return dict(x=x, y=y, yaw=math.atan2(target[1] - y, target[0] - x))
    raise ValueError("no known-free approach pose; acquire map evidence")
