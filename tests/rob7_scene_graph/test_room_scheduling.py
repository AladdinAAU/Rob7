"""Mapping updates must neither starve rooms nor exhaust inference failure capacity."""
import threading
import time

from rob7_scene_graph.agents import Agent
from rob7_scene_graph.pipeline import Pipeline
from test_agents import describe, graph_with_grounding
from test_engine import populated


VALUE = dict(category="mixed/open-plan", description="Partial seating and work area.", confidence="medium")


def pipeline_for(graph, tmp_path, monkeypatch, client):
    monkeypatch.setattr("rob7_scene_graph.pipeline.Agent", lambda role, directory, **kw: Agent(role, directory, client=client, **kw))
    for obj in graph.state["objects"].values():
        obj["crop_blobs"] = []  # this check isolates room scheduling
    reports = []
    pipeline = Pipeline(graph, tmp_path / "run", tmp_path, lambda: None, reports.append,
                        automatic=True, period_s=0, region_period_s=30)
    return pipeline, reports


def test_room_cooldown_does_not_block_other_rooms(tmp_path, monkeypatch):
    graph = graph_with_grounding(tmp_path)
    describe(graph, 1)
    describe(graph, 2)
    pipeline, reports = pipeline_for(graph, tmp_path, monkeypatch, lambda *args, **kw: (VALUE, {}))
    try:
        deadline = time.monotonic() + 2
        while len(reports) < 2 and time.monotonic() < deadline:
            pipeline.tick(True)
            if len(reports) == 1:
                graph.state["objects"]["1"]["visual_description"]["description"] = "Updated first-room evidence."
            time.sleep(.005)
        assert [r["region_id"] for r in reports] == ["A", "B"]
        assert pipeline.region_next_allowed["A"] > time.monotonic()
        assert pipeline.region_next_allowed["B"] > time.monotonic()
    finally:
        pipeline.close()


def test_superseded_room_work_is_coalesced_without_permanent_failure(tmp_path, monkeypatch):
    graph = populated(tmp_path)
    describe(graph, 1)
    entered, release = threading.Event(), threading.Event()

    def client(*args, **options):
        entered.set()
        release.wait(2)
        return VALUE, {}

    pipeline, reports = pipeline_for(graph, tmp_path, monkeypatch, client)
    try:
        pipeline.tick(True)
        assert entered.wait(1)
        graph.state["objects"]["1"]["visual_description"]["description"] = "Different room-defining evidence."
        release.set()
        deadline = time.monotonic() + 1
        while not reports and time.monotonic() < deadline:
            pipeline.tick(True)
            time.sleep(.005)
        assert reports[0]["status"] == "superseded"
        assert not pipeline.failed
        assert "A" in pipeline.regions_requested
        assert pipeline.region_next_allowed["A"] > time.monotonic()
    finally:
        release.set()
        pipeline.close()


def test_pipeline_reports_committed_unknown_separately_from_raw_guess(tmp_path, monkeypatch):
    graph = populated(tmp_path)
    describe(graph, 1)
    raw = dict(category="floor", description="A floor.", confidence="high")
    pipeline, reports = pipeline_for(graph, tmp_path, monkeypatch, lambda *a, **kw: (raw, {}))
    try:
        deadline = time.monotonic() + 1
        while not reports and time.monotonic() < deadline:
            pipeline.tick(True)
            time.sleep(.005)
        assert reports[0]["status"] == "hypothesis_applied"
        assert reports[0]["proposed_value"]["category"] == "floor"
        assert reports[0]["applied_value"]["category"] == "unknown"
        assert pipeline.agents["region_describer"].history[-1]["result"]["category"] == "unknown"
    finally:
        pipeline.close()
