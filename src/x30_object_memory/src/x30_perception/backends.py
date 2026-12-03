"""Load local YOLOE checkpoints and convert predictions to image-space instances."""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)


@dataclass
class Instance:
    label: str
    score: float
    box: list  # [x1, y1, x2, y2] pixels in the image the backend was given
    mask: np.ndarray | None = None  # bool (h, w) of that image


class Backend:
    """Interface shared by the prompted and checkpoint-vocabulary detectors."""

    name = 'base'
    has_masks = True

    def load(self) -> None:
        pass

    def prepare_vocab(self, phrases: list[str]) -> float:
        """Make `phrases` the active class list; returns milliseconds spent (0 when unchanged)."""
        return 0.0

    def predict(
        self, bgr: np.ndarray, phrases: list[str], conf: float, imgsz: int, iou: float, max_det: int
    ) -> list[Instance]:
        raise NotImplementedError

    def info(self) -> dict:
        return {'backend': self.name}


def _resolve_weights(weights: str, cache_dir: str) -> str:
    p = Path(weights)
    if p.is_absolute() and p.exists():
        return str(p)
    cand = Path(cache_dir) / weights
    if not cand.is_file():
        raise FileNotFoundError(f'local weights missing: {cand}')
    return str(cand)


def _to_instances(res, names: list[str], want_masks: bool) -> list[Instance]:
    if res.boxes is None or len(res.boxes) == 0:
        return []

    # Move tensors to the CPU so the rest of perception can work with NumPy.
    xyxy = res.boxes.xyxy.cpu().numpy()
    sc = res.boxes.conf.cpu().numpy()
    cl = res.boxes.cls.cpu().numpy().astype(int)
    masks = None
    if want_masks and res.masks is not None:
        masks = res.masks.data.cpu().numpy() > 0.5

    return [
        Instance(names[c], float(s), [float(v) for v in b], None if masks is None else masks[i])
        for i, (b, s, c) in enumerate(zip(xyxy, sc, cl))
    ]


class YoloeBackend(Backend):
    """YOLOE-seg with a per-phrase text-embedding cache.

    The text encoder is kept loaded (ultralytics rebuilds it on every `get_text_pe` call by default, ~2 s), embeddings of
    phrases already seen are reused, and the class head is only reset when the active phrase list changes."""

    name = 'yoloe'

    def __init__(
        self,
        weights: str = 'yoloe-11l-seg.pt',
        cache_dir: str = '/cache',
        device: str = '0',
        half: bool = True,
    ):
        self.weights, self.cache_dir, self.device, self.half = weights, cache_dir, device, half
        self.model = None
        self._pe: dict[str, object] = {}
        self._active: list[str] | None = None

    def load(self) -> None:
        from ultralytics import YOLOE

        if Path(self.cache_dir).is_dir():
            os.chdir(
                self.cache_dir
            )  # ultralytics looks for mobileclip_blt.ts in the working directory
        self.model = YOLOE(_resolve_weights(self.weights, self.cache_dir))
        self._predict_kwargs = {'quantize': 16} if self.half else {}
        log.info('loaded %s on device %s', self.weights, self.device)

    def prepare_vocab(self, phrases: list[str]) -> float:
        if phrases == self._active:
            return 0.0
        import torch

        t0 = time.perf_counter()

        # Encode each new phrase once, then stack embeddings in class-index order.
        missing = [p for p in dict.fromkeys(phrases) if p not in self._pe]
        if missing:
            emb = self.model.model.get_text_pe(missing, cache_clip_model=True)  # (1, M, D)
            for p, e in zip(missing, emb[0]):
                self._pe[p] = e

        pe = torch.stack([self._pe[p] for p in phrases])[None]
        self.model.set_classes(phrases, pe)
        self._active = list(phrases)
        return (time.perf_counter() - t0) * 1000.0

    def predict(self, bgr, phrases, conf, imgsz, iou, max_det):
        res = self.model.predict(
            bgr,
            conf=conf,
            imgsz=imgsz,
            iou=iou,
            max_det=max_det,
            device=self.device,
            verbose=False,
            retina_masks=True,
            **self._predict_kwargs,
        )[0]
        return _to_instances(res, phrases, True)

    def info(self):
        d = {
            'backend': self.name,
            'weights': self.weights,
            'device': self.device,
            'cached_phrases': len(self._pe),
        }
        try:
            import torch

            if torch.cuda.is_available():
                d['gpu'] = torch.cuda.get_device_name(0)
                d['gpu_mem_allocated_mb'] = round(torch.cuda.memory_allocated() / 2**20, 1)
                d['gpu_mem_peak_mb'] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
        except Exception:  # noqa: BLE001 - diagnostics only
            pass
        return d


class YoloePromptFreeBackend(YoloeBackend):
    """Use a checkpoint's complete built-in vocabulary, without text prompts."""

    name = 'yoloe_prompt_free'

    def load(self):
        from ultralytics import YOLOE

        self.model = YOLOE(_resolve_weights(self.weights, self.cache_dir))
        # The checkpoint's head supplies its own classes in this mode.
        if not hasattr(self.model.model.model[-1], 'lrpc'):
            raise ValueError('prompt_free mode requires a prompt-free YOLOE checkpoint')
        self._predict_kwargs = {'quantize': 16} if self.half else {}

    def prepare_vocab(self, phrases):
        if phrases:
            raise ValueError('prompt_free mode cannot restrict the checkpoint vocabulary')
        return 0.0

    def predict(self, bgr, phrases, conf, imgsz, iou, max_det):
        if phrases:
            raise ValueError('prompt_free mode does not accept category prompts')
        result = self.model.predict(
            bgr,
            conf=conf,
            imgsz=imgsz,
            iou=iou,
            max_det=max_det,
            device=self.device,
            verbose=False,
            retina_masks=True,
            **self._predict_kwargs,
        )[0]
        return _to_instances(result, result.names, True)
