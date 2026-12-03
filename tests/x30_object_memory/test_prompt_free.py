import json
import sys
from types import SimpleNamespace as N

import numpy as np
import pytest

from x30_object_memory.runtime import YoloDetector, load_config
from x30_perception.backends import Instance, YoloePromptFreeBackend
from test_runtime import config_file


def test_prompt_free_needs_no_clip_and_keeps_checkpoint_labels(tmp_path, monkeypatch):
    weights = tmp_path / 'prompt-free.pt'
    weights.write_bytes(b'fixture')
    calls = []
    class FakeBackend:
        def __init__(self, *args):
            self.model = N(names={0: 'pillow', 4584: 'unusual object'})
        def load(self):
            calls.append('load')
        def prepare_vocab(self, prompts):
            assert prompts == []
        def predict(self, image, prompts, *args):
            assert prompts == []
            return [Instance('unusual object', .9, [0,0,2,2], np.ones(image.shape[:2], bool))]
    monkeypatch.setattr('x30_perception.backends.YoloePromptFreeBackend', FakeBackend)
    monkeypatch.setitem(sys.modules, 'ultralytics', N(settings={}))
    settings = dict(mode='prompt_free', weights=str(weights), cache_dir=str(tmp_path),
                    vocabulary=[], device='cpu', half=False, confidence=.25, imgsz=640)
    detector = YoloDetector(settings)
    result = detector(np.zeros((2, 2, 3), np.uint8))
    assert result[0]['label'] == 'unusual object'
    assert detector.provenance['vocabulary_source'] == 'checkpoint'
    assert calls == ['load']
    assert not (tmp_path / 'mobileclip_blt.ts').exists()


def test_prompt_free_rejects_text_checkpoint_and_prompt_restriction(monkeypatch):
    monkeypatch.setitem(sys.modules, 'ultralytics', N(YOLOE=lambda _: N(model=N(model=[N()]))))
    backend = YoloePromptFreeBackend(__file__, '.', 'cpu', False)
    with pytest.raises(ValueError, match='prompt-free YOLOE checkpoint'):
        backend.load()
    with pytest.raises(ValueError, match='cannot restrict'):
        backend.prepare_vocab(['chair'])


def test_legacy_text_config_remains_valid(tmp_path):
    path, cfg = config_file(tmp_path)
    cfg['yolo'].pop('mode', None)
    cfg['yolo']['vocabulary'] = ['chair']
    path.write_text(json.dumps(cfg))
    assert load_config(path)['yolo']['vocabulary'] == ['chair']
