import json

import pytest
from rob7_scene_graph import engine


def test_windows_reader_lock_is_retried_without_losing_snapshot(tmp_path, monkeypatch):
    target = tmp_path / "graph.json"
    target.write_text('{"revision":1}')
    replace = engine.os.replace
    calls = []

    def locked_once(source, destination):
        calls.append(destination)
        if len(calls) == 1:
            assert json.loads(target.read_bytes()) == {"revision": 1}
            error = PermissionError("sharing conflict")
            error.winerror = 5
            raise error
        replace(source, destination)

    monkeypatch.setattr(engine.os, "replace", locked_once)
    monkeypatch.setattr(engine.time, "sleep", lambda _: None)
    engine.atomic(target, {"revision": 2})
    assert len(calls) == 2
    assert json.loads(target.read_bytes()) == {"revision": 2}
    assert not list(tmp_path.glob(".tmp-*"))


def test_persistent_lock_is_bounded_and_preserves_previous_snapshot(
    tmp_path, monkeypatch
):
    target = tmp_path / "graph.json"
    target.write_text('{"revision":1}')
    calls = []

    def always_locked(*_):
        calls.append(1)
        error = PermissionError("persistent access denial")
        error.winerror = 5
        raise error

    monkeypatch.setattr(engine.os, "replace", always_locked)
    monkeypatch.setattr(engine.time, "sleep", lambda _: None)
    with pytest.raises(PermissionError):
        engine.atomic(target, {"revision": 2})
    assert len(calls) == 4
    assert json.loads(target.read_bytes()) == {"revision": 1}
    assert not list(tmp_path.glob(".tmp-*"))
