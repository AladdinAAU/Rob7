"""Whole-instruction deadlines also cover nonregional stages and model contention."""

import threading
import time

import pytest

from rob7_scene_graph import model_client


def test_transport_model_slot_wait_has_a_deadline(monkeypatch):
    slot = threading.Semaphore(0)
    monkeypatch.setattr(model_client, "MODEL_SLOT", slot)
    opened = []
    monkeypatch.setattr(
        model_client.urllib.request, "urlopen", lambda *a, **kw: opened.append(kw)
    )
    started = time.monotonic()
    with pytest.raises(TimeoutError, match="inference slot"):
        model_client.chat([], {}, timeout_s=0.05)
    assert time.monotonic() - started < 0.5 and not opened


def test_transport_releases_model_slot_on_network_failure(monkeypatch):
    slot = threading.Semaphore(1)
    monkeypatch.setattr(model_client, "MODEL_SLOT", slot)

    def unavailable(*args, **kwargs):
        assert 0 < kwargs["timeout"] <= 0.201
        raise TimeoutError("transport timeout")

    monkeypatch.setattr(model_client.urllib.request, "urlopen", unavailable)
    with pytest.raises(TimeoutError, match="transport timeout"):
        model_client.chat([], {}, timeout_s=0.2)
    assert slot.acquire(blocking=False)
