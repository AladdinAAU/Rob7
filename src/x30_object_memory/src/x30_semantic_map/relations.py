"""Infer object relations from map-frame boxes and viewer position."""

from __future__ import annotations

import math

import numpy as np

from .config import RelationsCfg
from .datatypes import MapObject
from .semantic_map import box_of


def _footprint_overlap(a_lo, a_hi, b_lo, b_hi) -> float:
    """Overlap area of the XY footprints divided by the smaller footprint area."""
    ov = np.maximum(0.0, np.minimum(a_hi[:2], b_hi[:2]) - np.maximum(a_lo[:2], b_lo[:2]))
    inter = float(ov[0] * ov[1])
    small = min(float(np.prod(a_hi[:2] - a_lo[:2])), float(np.prod(b_hi[:2] - b_lo[:2])))
    return inter / small if small > 1e-9 else 0.0


def box_gap(a: MapObject, b: MapObject) -> float:
    """Euclidean gap between the two boxes (0 when they touch or overlap)."""
    a_lo, a_hi = box_of(a.position, a.size)
    b_lo, b_hi = box_of(b.position, b.size)
    gap = np.maximum(0.0, np.maximum(a_lo - b_hi, b_lo - a_hi))
    return float(np.linalg.norm(gap))


def pair_relations(a: MapObject, b: MapObject, cfg: RelationsCfg) -> list[str]:
    """How `a` relates to `b`: subset of ['on', 'under', 'near', 'next to']."""
    out: list[str] = []
    a_lo, a_hi = box_of(a.position, a.size)
    b_lo, b_hi = box_of(b.position, b.size)

    # Stacked objects need both footprint overlap and contact between their faces.
    overlap = _footprint_overlap(a_lo, a_hi, b_lo, b_hi)
    if overlap >= cfg.on_overlap:
        if -cfg.on_tol_m <= a_lo[2] - b_hi[2] <= cfg.on_tol_m and a.position[2] > b.position[2]:
            out.append('on')
        elif -cfg.on_tol_m <= b_lo[2] - a_hi[2] <= cfg.on_tol_m and a.position[2] < b.position[2]:
            out.append('under')

    # Use surface distance so that object size does not hide neighbouring objects.
    gap = box_gap(a, b)
    if gap <= cfg.near_m:
        out.append('near')
        if 'on' not in out and 'under' not in out and gap <= 0.5 * cfg.near_m:
            out.append('next to')
    return out


def viewer_relation(
    a_pos: np.ndarray, b_pos: np.ndarray, viewer: tuple[float, float, float], cfg: RelationsCfg
) -> str:
    """Where `a` is relative to `b` as seen from the viewer: 'left of', 'right of', 'in front of' (closer to the
    viewer) or 'behind' (farther)."""
    fx, fy = b_pos[0] - viewer[0], b_pos[1] - viewer[1]
    n = math.hypot(fx, fy)
    if n < 1e-6:
        return 'near'
    fx, fy = fx / n, fy / n  # unit vector viewer -> b
    vx, vy = a_pos[0] - b_pos[0], a_pos[1] - b_pos[1]
    along = vx * fx + vy * fy  # + = farther from the viewer than b
    lateral = -vx * fy + vy * fx  # + = left of the viewing direction
    ang = math.degrees(math.atan2(lateral, -along))  # 0 = in front of b (closer), 180 = behind b
    a = abs(ang)
    if a <= cfg.front_back_deg:
        return 'in front of'
    if a >= 180.0 - cfg.front_back_deg:
        return 'behind'
    return 'left of' if lateral > 0 else 'right of'


def between(a: MapObject, b: MapObject, c: MapObject, cfg: RelationsCfg) -> bool:
    """True if `a` lies between `b` and `c` (projection inside the segment, close to it in the floor plane)."""
    p, q, r = a.position[:2], b.position[:2], c.position[:2]
    seg = r - q
    length = float(np.linalg.norm(seg))
    if length < 0.3:
        return False
    t = float((p - q) @ seg) / (length * length)
    if not (0.1 <= t <= 0.9):
        return False
    perp = float(np.linalg.norm(p - (q + t * seg)))
    return perp <= cfg.between_tol_m + 0.5 * float(np.max(a.size[:2]))
