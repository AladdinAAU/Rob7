"""Per-object attributes derived from geometry, thermal statistics and image crops (no ROS imports)."""

from __future__ import annotations

import math
from collections.abc import Sequence

import cv2
import numpy as np


DEFAULT_PALETTE: dict[str, tuple[int, int, int]] = {
    'black': (20, 20, 20),
    'white': (240, 240, 240),
    'gray': (128, 128, 128),
    'red': (200, 30, 30),
    'orange': (240, 130, 20),
    'yellow': (235, 210, 40),
    'green': (40, 150, 60),
    'blue': (40, 80, 200),
    'purple': (130, 60, 160),
    'pink': (240, 150, 190),
    'brown': (110, 70, 40),
    'beige': (215, 195, 155),
}


# Image decoding and crop quality
def decode_jpeg(data: bytes) -> np.ndarray | None:
    """Decode to an RGB uint8 array, or None when the bytes are not an image."""
    if not data:
        return None
    arr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if arr is None:
        return None
    return cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)


def ahash(rgb: np.ndarray) -> int:
    """64-bit average hash; near-identical views have a small Hamming distance."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    small = cv2.resize(gray, (8, 8), interpolation=cv2.INTER_AREA)
    bits = (small > small.mean()).flatten()
    out = 0
    for b in bits:
        out = (out << 1) | int(b)
    return out


def sharpness(rgb: np.ndarray) -> float:
    """Estimate sharpness from edge variation after capping the image size."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    scale = 96.0 / max(h, w)
    if scale < 1.0:
        gray = cv2.resize(
            gray, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA
        )
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def view_quality(score: float, box_area_px: float, sharp: float, sharpness_weight: float) -> float:
    """Larger, sharper, more confident crops are better views. Sharpness is squashed into [0, 1]."""
    sharp_term = 1.0 - math.exp(-sharp / 150.0)
    size_term = math.sqrt(max(box_area_px, 1.0)) / 100.0
    return float(score * size_term * (1.0 - sharpness_weight + sharpness_weight * sharp_term))


# Colour estimation from the centre of an object crop
def _palette_arrays(palette: dict[str, Sequence[int]] | None):
    pal = palette or DEFAULT_PALETTE
    names = list(pal)
    rgb = np.array([pal[n] for n in names], dtype=np.uint8).reshape(-1, 1, 3)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
    return names, lab


def colour_names(
    jpeg: bytes, palette: dict[str, Sequence[int]] | None = None, inner: float = 0.6
) -> list[tuple[str, float]]:
    """Colour names of the centre of a crop with their pixel fractions, most frequent first.

    The crop is a box around the object, so only its inner `inner` fraction (per side) is used to keep most of the
    background out. Pixels are assigned to the nearest palette colour in CIE Lab.
    """
    rgb = decode_jpeg(jpeg)
    if rgb is None:
        return []
    h, w = rgb.shape[:2]
    mh, mw = int(h * (1 - inner) / 2), int(w * (1 - inner) / 2)
    core = rgb[mh : h - mh or None, mw : w - mw or None]
    if core.size == 0:
        core = rgb
    if max(core.shape[:2]) > 64:
        s = 64.0 / max(core.shape[:2])
        core = cv2.resize(
            core,
            (max(1, int(core.shape[1] * s)), max(1, int(core.shape[0] * s))),
            interpolation=cv2.INTER_AREA,
        )
    names, ref = _palette_arrays(palette)
    lab = (
        cv2.cvtColor(np.ascontiguousarray(core), cv2.COLOR_RGB2LAB)
        .reshape(-1, 3)
        .astype(np.float32)
    )
    d = ((lab[:, None, :] - ref[None, :, :]) ** 2).sum(axis=2)
    idx = d.argmin(axis=1)
    counts = np.bincount(idx, minlength=len(names)).astype(float)
    frac = counts / counts.sum()
    order = np.argsort(-frac, kind='stable')
    return [(names[i], float(frac[i])) for i in order if frac[i] > 0.0]


def dominant_colour(jpeg: bytes, palette: dict[str, Sequence[int]] | None = None) -> str:
    res = colour_names(jpeg, palette)
    return res[0][0] if res else ''
