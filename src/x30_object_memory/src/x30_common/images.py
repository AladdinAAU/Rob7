"""Selected X30 VLM image encoding, without token estimates or ROS helpers."""
from __future__ import annotations
import base64
import io
from pathlib import Path
from typing import Any
import numpy as np
from PIL import Image as _PIL

def _to_pil(img: Any):
    if _PIL is None:
        raise RuntimeError("Pillow is required for image encoding (pip install pillow)")
    if isinstance(img, _PIL.Image):
        return img
    if isinstance(img, (str, Path)):
        return _PIL.open(img)
    if isinstance(img, (bytes, bytearray)):
        return _PIL.open(io.BytesIO(bytes(img)))
    if isinstance(img, np.ndarray):
        arr = img
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8) if arr.max() > 1.5 else (arr * 255).astype(np.uint8)
        if arr.ndim == 3 and arr.shape[2] == 4:
            arr = arr[:, :, :3]
        return _PIL.fromarray(arr)
    raise TypeError(f"cannot encode image of type {type(img).__name__}")


def encode_image(img: Any, max_side: int | None = 512, quality: int = 80, fmt: str = "JPEG") -> bytes:
    """Encode to JPEG (or PNG) bytes, downscaling so the longest side is at most `max_side` (keeps aspect)."""
    pil = _to_pil(img)
    if pil.mode not in ("RGB", "L"):
        pil = pil.convert("RGB")
    if max_side and max(pil.size) > max_side:
        scale = max_side / max(pil.size)
        pil = pil.resize((max(1, round(pil.width * scale)), max(1, round(pil.height * scale))), _PIL.BILINEAR)
    out = io.BytesIO()
    if fmt.upper() == "PNG":
        pil.save(out, format="PNG")
    else:
        pil.convert("RGB").save(out, format="JPEG", quality=quality)
    return out.getvalue()


def to_data_url(data: bytes, mime: str = "image/jpeg") -> str:
    return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"


def image_part(img: Any, max_side: int | None = 512, quality: int = 80) -> dict:
    """An OpenAI chat content part holding the image as a data URL."""
    data = img if isinstance(img, (bytes, bytearray)) and max_side is None else encode_image(img, max_side, quality)
    return {"type": "image_url", "image_url": {"url": to_data_url(bytes(data))}}


def count_images(messages: list[dict]) -> int:
    n = 0
    for m in messages:
        c = m.get("content")
        if isinstance(c, list):
            n += sum(1 for p in c if isinstance(p, dict) and p.get("type") == "image_url")
    return n

