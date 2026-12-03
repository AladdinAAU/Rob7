import json
import math
import numpy as np
import pytest
from conftest import observation
from x30_object_memory.frame_archive import FrameArchive, duplicate_view


def test_two_hz_originals_survive_duplicate_filter_and_restart(tmp_path):
    archive = FrameArchive(tmp_path / "archive")
    for i in range(20):
        b = observation(i, stamp_ns=1_000_000_000 + i * 500_000_000)
        archive.save(b.manifest, b.parts[0])
    assert len(list((archive.root / "records").glob("*.json"))) == 20
    selected = archive.select()
    assert selected["captured"] == 20 and len(selected["selected_ids"]) == 1
    assert selected["omitted_by_budget"] == 0
    assert FrameArchive(archive.root).select() == selected
    # A no-op filtering pass neither loses originals nor duplicates the index.
    assert archive.select() == selected
    assert len(list((archive.root / "records").glob("*.json"))) == 20


def test_pose_and_direction_diversity_and_quota(tmp_path):
    a = observation().manifest
    archive = FrameArchive(tmp_path / "archive")
    b = observation()
    archive.save(a, b.parts[0])
    b = observation(1)
    b.manifest["T_map_camera"]["matrix"][3] = 2.0
    archive.save(b.manifest, b.parts[0])
    b = observation(2)
    b.manifest["T_map_camera"]["matrix"] = [
        0,
        0,
        1,
        0,
        0,
        1,
        0,
        0,
        -1,
        0,
        0,
        0,
        0,
        0,
        0,
        1,
    ]
    archive.save(b.manifest, b.parts[0])
    assert len(archive.select()["selected_ids"]) == 3
    with pytest.raises(ValueError, match="quota"):
        FrameArchive(tmp_path / "tiny", quota_bytes=1).save(a, b.parts[0])
    assert len(list((archive.root / "records").glob("*.json"))) == 3


def test_live_memory_no_tile_or_cooldown_gate(factory):
    now = [1_000_000_000]
    memory = factory(clock=lambda: now[0])
    for i in range(4):
        now[0] = 1_000_000_000 + i * 500_000_000

        def move(m, p):
            m["T_map_camera"]["matrix"][3] = float(i)

        memory.accept(observation(i, stamp_ns=now[0], mutate=move).wire)
    assert memory.objects()["sections"] == {}
    assert len(memory.objects()["frames"]) == 4
    assert memory.objects()["frame_stats"]["processed"] == 4
    records = list((memory.archive.root / "records").glob("*.json"))
    assert len(records) == 4
    assert all(
        json.loads(p.read_bytes())["association_status"] == "associated"
        for p in records
    )


def test_duplicate_scene_keeps_the_frame_grounding_current_object_crops(factory):
    from conftest import observation
    from x30_object_memory.contract import digest

    now = [1_000_000_000]
    memory = factory(clock=lambda: now[0])
    memory.accept(observation().wire)
    now[0] = 6_000_000_000

    def same_pixels_new_source(m, parts):
        parts[0] += b"new-acquisition"

    bundle = observation(5, stamp_ns=now[0], mutate=same_pixels_new_source)
    memory.accept(bundle.wire)
    state = memory.store.state
    current = state["objects"][0]["views"][0]
    assert current["evidence"]["source_rgb_sha256"] == digest(bundle.parts[0])
    assert current["evidence"]["source_rgb_sha256"] in {
        f["blob"] for f in state["frames"].values()
    }


def test_slow_selection_read_does_not_block_capture_save(tmp_path, monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from pathlib import Path

    archive = FrameArchive(tmp_path / "archive")
    first = observation()
    archive.save(first.manifest, first.parts[0])
    reading = threading.Event()
    release = threading.Event()
    original = Path.read_bytes

    def slow_read(path):
        if path.parent == archive.root / "records":
            reading.set()
            assert release.wait(3)
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", slow_read)
    with ThreadPoolExecutor(max_workers=2) as pool:
        selector = pool.submit(archive.select)
        try:
            assert reading.wait(1)
            second = observation(1)
            writer = pool.submit(archive.save, second.manifest, second.parts[0])
            assert writer.result(timeout=1)
        finally:
            release.set()
        selector.result(timeout=3)
    assert len(list((archive.root / "records").glob("*.json"))) == 2
