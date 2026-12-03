"""Project camera-frame LiDAR points into image masks and estimate 3D objects.

The acquisition bundle supplies the timing and transforms used to align the scan.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .camera_model import CameraModel, apply


@dataclass
class ProjectorParams:
    # Range and visibility
    min_range_m: float = 0.6  # Reject returns from the robot's own body.
    max_range_m: float = 30.0
    occlusion_window_px: int = 5  # Odd window in image pixels. Values <= 1 disable it.
    occlusion_abs_tol_m: float = 0.10
    occlusion_rel_tol: float = 0.04  # tolerance = abs + rel * depth

    # Mask sampling
    mask_erode_px: int = 2  # shrink masks by this much before collecting points (edge bleed)
    erode_min_area_px: int = 400  # do not erode tiny masks
    min_points: int = 5  # fewer lidar points in the mask -> bearing_only

    # Foreground clustering
    depth_gap_abs_m: float = 0.25  # Split sorted depths at jumps larger than abs + rel * depth.
    depth_gap_rel: float = 0.04
    # A nearer cluster must have at least this fraction of the largest cluster's points.
    cluster_keep_frac: float = 0.4
    euclid_eps_m: float = 0.30  # 3D connectivity radius = eps + eps_rel * median depth
    euclid_eps_rel: float = 0.03
    extent_percentiles: tuple = (2.0, 98.0)
    max_points_per_mask: int = 3000  # random subsampling cap (speed)


@dataclass
class ProjectedPoints:
    u: np.ndarray  # (N,) int pixel column in the working image
    v: np.ndarray  # (N,) int pixel row
    depth: np.ndarray  # (N,) float, z in the camera frame
    xyz: np.ndarray  # (N,3) float, camera frame
    stats: dict = field(default_factory=dict)


@dataclass
class Lift:
    bearing_only: bool
    n_points: int  # points inside the mask before clustering
    n_used: int  # points of the kept cluster
    median_depth: float  # NaN if bearing_only
    centroid: np.ndarray | None  # (3,) in the output frame
    extent: np.ndarray | None  # (3,) axis-aligned size in the output frame
    bearing_cam: np.ndarray  # (3,) unit viewing ray through the mask centre, camera frame
    points_cam: np.ndarray  # (n_used,3) kept points, camera frame (for debugging / thermal)
    reason: str = ''


def _shift_reduce(img: np.ndarray, r: int, op, pad) -> np.ndarray:
    """Separable (2r+1)x(2r+1) window reduction with `op` (np.minimum / np.maximum), borders padded with `pad`."""

    def one_axis(a, axis):
        out = a.copy()
        for d in range(1, r + 1):
            sl_a, sl_b = [slice(None)] * 2, [slice(None)] * 2
            sl_a[axis], sl_b[axis] = slice(d, None), slice(None, -d)
            out[tuple(sl_a)] = op(out[tuple(sl_a)], a[tuple(sl_b)])
            out[tuple(sl_b)] = op(out[tuple(sl_b)], a[tuple(sl_a)])
            edge_lo, edge_hi = [slice(None)] * 2, [slice(None)] * 2
            edge_lo[axis], edge_hi[axis] = slice(0, d), slice(-d, None)
            out[tuple(edge_lo)] = op(out[tuple(edge_lo)], pad)
            out[tuple(edge_hi)] = op(out[tuple(edge_hi)], pad)
        return out

    return one_axis(one_axis(img, 0), 1)


def erode_mask(mask: np.ndarray, r: int) -> np.ndarray:
    """Binary erosion with a square window; image borders do not erode (objects cut by the frame keep their edge)."""
    if r <= 0:
        return mask
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return mask
    y0, y1 = max(ys.min() - r, 0), min(ys.max() + r + 1, mask.shape[0])
    x0, x1 = max(xs.min() - r, 0), min(xs.max() + r + 1, mask.shape[1])
    sub = mask[y0:y1, x0:x1].astype(np.uint8)
    # padding with 1 only where the crop touches the image border, 0 elsewhere (the crop includes an r margin of zeros)
    er = _shift_reduce(sub, r, np.minimum, 1)
    out = np.zeros_like(mask, dtype=bool)
    out[y0:y1, x0:x1] = er.astype(bool)
    return out


def project_points(cam: CameraModel, pts_cam: np.ndarray, p: ProjectorParams) -> ProjectedPoints:
    """Project camera-frame points, keep those inside the image and range limits, drop occluded ones."""
    stats = {'input': int(pts_cam.shape[0])}
    if pts_cam.shape[0] == 0:
        return ProjectedPoints(
            np.zeros(0, np.int32), np.zeros(0, np.int32), np.zeros(0), np.zeros((0, 3)), stats
        )

    # Keep valid projections within the image and sensor range.
    pts = np.asarray(pts_cam, np.float64)
    uv, valid = cam.project(pts)
    inb = valid & cam.in_bounds(uv)
    z = pts[:, 2]
    rng = np.linalg.norm(pts, axis=1)
    inb &= (rng >= p.min_range_m) & (rng <= p.max_range_m)
    pts, uv, z = pts[inb], uv[inb], z[inb]
    u = np.clip(uv[:, 0].astype(np.int32), 0, cam.width - 1)
    v = np.clip(uv[:, 1].astype(np.int32), 0, cam.height - 1)
    stats['in_image'] = int(z.size)

    if p.occlusion_window_px > 1 and z.size:
        # Sort by pixel, then depth, to take the nearest return at each pixel.
        key = v.astype(np.int64) * cam.width + u
        order = np.lexsort((z, key))
        ks = key[order]
        first = np.ones(ks.size, bool)
        first[1:] = ks[1:] != ks[:-1]
        zbuf = np.full(cam.height * cam.width, np.inf)
        zbuf[ks[first]] = z[order][first]
        zmin = _shift_reduce(
            zbuf.reshape(cam.height, cam.width), p.occlusion_window_px // 2, np.minimum, np.inf
        )
        # Compare against nearby pixels too so small projection offsets do not reveal background.
        visible = z <= zmin[v, u] + p.occlusion_abs_tol_m + p.occlusion_rel_tol * z
        stats['occluded'] = int((~visible).sum())
        pts, z, u, v = pts[visible], z[visible], u[visible], v[visible]

    stats['kept'] = int(z.size)
    return ProjectedPoints(u, v, z, pts, stats)


def _depth_cluster(depth: np.ndarray, p: ProjectorParams) -> np.ndarray:
    """Boolean selection of the foreground depth cluster among points sorted arbitrarily."""
    order = np.argsort(depth)
    d = depth[order]
    brk = np.nonzero(np.diff(d) > p.depth_gap_abs_m + p.depth_gap_rel * d[:-1])[0] + 1
    bounds = np.concatenate([[0], brk, [d.size]])
    counts = np.diff(bounds)
    ok = np.nonzero(counts >= max(p.cluster_keep_frac * counts.max(), p.min_points))[0]
    if ok.size == 0:
        return np.zeros(depth.size, bool)
    c = ok[0]  # clusters are in increasing depth: the nearest supported one
    sel = np.zeros(depth.size, bool)
    sel[order[bounds[c] : bounds[c + 1]]] = True
    return sel


def _largest_component(pts: np.ndarray, eps: float) -> np.ndarray:
    """Boolean selection of the largest group of points connected through voxels of size eps (26-neighbourhood)."""
    if pts.shape[0] < 2:
        return np.ones(pts.shape[0], bool)
    vox = np.floor(pts / eps).astype(np.int64)
    uniq, inv, counts = np.unique(vox, axis=0, return_inverse=True, return_counts=True)
    inv = inv.reshape(-1)
    index = {tuple(k): i for i, k in enumerate(uniq)}
    label = -np.ones(len(uniq), int)
    sizes = []
    offsets = [
        (a, b, c)
        for a in (-1, 0, 1)
        for b in (-1, 0, 1)
        for c in (-1, 0, 1)
        if (a, b, c) != (0, 0, 0)
    ]

    # Traverse occupied voxels and count the original points in each component.
    for s in range(len(uniq)):
        if label[s] >= 0:
            continue
        lab = len(sizes)
        label[s] = lab
        stack, total = [s], 0
        while stack:
            i = stack.pop()
            total += counts[i]
            k = uniq[i]
            for o in offsets:
                j = index.get((k[0] + o[0], k[1] + o[1], k[2] + o[2]))
                if j is not None and label[j] < 0:
                    label[j] = lab
                    stack.append(j)
        sizes.append(total)
    return label[inv] == int(np.argmax(sizes))


def estimate_object(
    pts_cam: np.ndarray, p: ProjectorParams, T_out_cam: np.ndarray | None = None
) -> tuple[bool, dict]:
    """Robust 3D estimate from candidate camera-frame points. Returns (ok, dict with points/centroid/extent/median_depth)."""
    if pts_cam.shape[0] < p.min_points:
        return False, {'reason': 'too_few_points'}

    # Isolate the foreground in depth, then discard disconnected points in 3D.
    sel = _depth_cluster(pts_cam[:, 2], p)
    if sel.sum() < p.min_points:
        return False, {'reason': 'no_supported_depth_cluster'}
    pts = pts_cam[sel]
    md = float(np.median(pts[:, 2]))
    comp = _largest_component(pts, p.euclid_eps_m + p.euclid_eps_rel * md)
    if comp.sum() < p.min_points:
        return False, {'reason': 'fragmented'}
    pts = pts[comp]

    # Compute the axis-aligned extent after transforming into the requested frame.
    out = apply(T_out_cam, pts) if T_out_cam is not None else pts
    lo, hi = np.percentile(out, p.extent_percentiles, axis=0)
    return True, {
        'points': pts,
        'centroid': np.median(out, axis=0),
        'extent': hi - lo,
        'median_depth': float(np.median(pts[:, 2])),
    }


def lift_mask(
    proj: ProjectedPoints,
    mask: np.ndarray,
    cam: CameraModel,
    p: ProjectorParams,
    T_out_cam: np.ndarray | None = None,
    rng: np.random.Generator | None = None,
) -> Lift:
    """Estimate the 3D position of one mask (bool array at the working resolution of `cam`)."""
    area = int(mask.sum())
    ys, xs = np.nonzero(mask)
    if area == 0:
        raise ValueError('empty mask')

    # Keep an image ray even if the mask has too little LiDAR support for a 3D estimate.
    bearing = cam.rays(np.array([[xs.mean() + 0.5, ys.mean() + 0.5]]))[0]
    m = erode_mask(mask, p.mask_erode_px) if area >= p.erode_min_area_px else mask
    if not m.any():
        m = mask

    inside = m[proj.v, proj.u] if proj.u.size else np.zeros(0, bool)
    pts = proj.xyz[inside]
    n_in = int(pts.shape[0])
    if n_in > p.max_points_per_mask:
        rng = rng or np.random.default_rng(0)
        pts = pts[rng.choice(n_in, p.max_points_per_mask, replace=False)]

    ok, est = estimate_object(pts, p, T_out_cam)
    if not ok:
        return Lift(
            True, n_in, 0, float('nan'), None, None, bearing, np.zeros((0, 3)), est['reason']
        )
    return Lift(
        False,
        n_in,
        int(est['points'].shape[0]),
        est['median_depth'],
        est['centroid'],
        est['extent'],
        bearing,
        est['points'],
    )
