import json
import threading
import time

from rob7_scene_graph.agents import Agent
from rob7_scene_graph.pipeline import Pipeline
from test_agents import graph_with_grounding
from test_engine import event


def test_two_agent_pipeline_keeps_measurements_running_and_reuses_results(
    tmp_path, monkeypatch
):
    graph = graph_with_grounding(tmp_path)
    graph.state["objects"]["2"]["position"] = [0.5, 0.5, 0]
    graph._geometry_links(graph.state)
    gate = threading.Event()
    started = threading.Event()
    calls = []
    reports = []
    monkeypatch.setattr("rob7_scene_graph.agents.images", lambda *args: [])

    def client(messages, schema, **options):
        packet = json.loads(messages[-1]["content"][0]["text"])
        calls.append((packet["role"], threading.current_thread().name))
        if packet["role"] == "region_describer":
            return (
                dict(
                    category="living room",
                    description="A partially observed room.",
                    confidence="medium",
                ),
                {},
            )
        if packet["role"] == "describer":
            started.set()
            assert gate.wait(timeout=3)
            return (
                dict(
                    category="chair",
                    description="A chair.",
                    attributes=["brown"],
                    extent="whole",
                    confidence="medium",
                ),
                {},
            )
        return (
            dict(
                relations=[
                    dict(
                        subject_id=1,
                        target_id=2,
                        relation="can provide seating at",
                        confidence="medium",
                    )
                ]
            ),
            {},
        )

    monkeypatch.setattr(
        "rob7_scene_graph.pipeline.Agent",
        lambda role, directory, **kwargs: Agent(
            role, directory, client=client, **kwargs
        ),
    )
    pipeline = Pipeline(
        graph, tmp_path / "run", tmp_path, lambda: None, reports.append, period_s=0.0
    )
    try:
        pipeline.request("all")
        pipeline.tick(True)
        assert started.wait(timeout=1)
        baseline = graph.state["revision"]
        graph.ingest(event("observation", dict(objects=[], viewpoints=[]), 4))
        assert (
            graph.state["revision"] > baseline
            and not pipeline.pending["describer"][0].done()
        )
        gate.set()
        deadline = time.monotonic() + 4
        while time.monotonic() < deadline and (
            pipeline.requested
            or pipeline.regions_requested
            or pipeline.pending
            or pipeline.connect_requested
        ):
            pipeline.tick(True)
            time.sleep(0.01)
        assert len(reports) >= 4 and all(
            r["status"] == "hypothesis_applied"
            or "changed during inference" in r.get("error", "")
            for r in reports
        )
        assert {role for role, _ in calls} == {
            "describer",
            "connector",
            "region_describer",
        }
        assert all(name.startswith("qwen-" + role) for role, name in calls)
        for _ in range(10):
            pipeline.tick(True)
        assert not pipeline.pending
    finally:
        gate.set()
        pipeline.close()


def test_rerun_all_reprocesses_every_eligible_object_and_region(tmp_path, monkeypatch):
    graph = graph_with_grounding(tmp_path)
    graph.state["objects"]["2"]["position"] = [0.5, 0.5, 0]
    graph._geometry_links(graph.state)
    calls, reports = [], []
    monkeypatch.setattr("rob7_scene_graph.agents.images", lambda *args: [])

    def client(messages, schema, **options):
        packet = json.loads(messages[-1]["content"][0]["text"])
        calls.append(packet)
        if packet["role"] == "describer":
            return (
                dict(
                    category="chair" if packet["object_id"] == 1 else "table",
                    description="Visible furniture.",
                    attributes=[],
                    extent="partial",
                    confidence="medium",
                ),
                {},
            )
        if packet["role"] == "region_describer":
            return (
                dict(
                    category="living room",
                    description="A partial room view.",
                    confidence="medium",
                ),
                {},
            )
        return dict(relations=[]), {}

    monkeypatch.setattr(
        "rob7_scene_graph.pipeline.Agent",
        lambda role, directory, **kw: Agent(role, directory, client=client, **kw),
    )
    pipeline = Pipeline(
        graph,
        tmp_path / "run",
        tmp_path,
        lambda: None,
        reports.append,
        period_s=0,
        region_period_s=0,
    )
    try:

        def drain():
            deadline = time.monotonic() + 3
            while (
                pipeline.requested
                or pipeline.regions_requested
                or pipeline.pending
                or pipeline.connect_requested
            ) and time.monotonic() < deadline:
                pipeline.tick(True)
                time.sleep(0.005)
            assert (
                not pipeline.requested
                and not pipeline.regions_requested
                and not pipeline.pending
                and not pipeline.connect_requested
            )

        pipeline.request("all")
        drain()
        initial = len(calls)
        pipeline.request("rerun")
        drain()
        fresh = calls[initial:]
        assert sorted(p["object_id"] for p in fresh if p["role"] == "describer") == [
            1,
            2,
        ]
        room_calls = [p for p in fresh if p["role"] == "region_describer"]
        assert len(room_calls) == 1 and "region_id" not in room_calls[0]
        assert len(room_calls[0]["context"]["object_groups"]) == 2
        assert all(
            ":rerun:" in p["request_id"]
            for p in reports[initial:]
            if p["agent"] != "connector"
        )
    finally:
        pipeline.close()
