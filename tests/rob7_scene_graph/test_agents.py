import copy
import json
import threading

from rob7_scene_graph.agents import Agent
from rob7_scene_graph.enrichment import apply_result, description_job
from test_engine import event, populated


def graph_with_grounding(tmp_path, geometry=None):
    graph = populated(tmp_path)
    obj = copy.deepcopy(graph.state["objects"]["2"])
    obj["crop_blobs"] = ["d" * 64]
    view = {k: v for k, v in graph.state["viewpoints"]["v"].items() if k != "region_id"}
    view.update(
        camera_calibration=dict(
            width=100, height=100, K=[80, 0, 50, 0, 80, 50, 0, 0, 1]
        ),
        object_boxes={"1": [0, 0, 40, 40], "2": [50, 50, 90, 90]},
        observed_object_revisions={"1": 1, "2": 1},
        object_geometry=geometry
        or {
            str(i): dict(
                position=[0.5 if i == 1 else 2.5, 0.5, 0],
                size=[1.0, 1.0, 1.0],
                stamp_ns=2,
                source="test_acquisition",
            )
            for i in (1, 2)
        },
    )
    graph.ingest(event("observation", dict(objects=[obj], viewpoints=[view]), 3))
    return graph


def describe(graph, identity):
    packet, _, spec = description_job(graph.state, identity)
    result = dict(
        category="chair" if identity == 1 else "table",
        description="A visible piece of furniture.",
        attributes=["brown"],
        extent="whole",
        confidence="medium",
    )
    apply_result(graph, packet, result, spec)


def test_object_rerun_keeps_prior_claim(tmp_path):
    graph = graph_with_grounding(tmp_path)
    describe(graph, 1)
    old_claims = copy.deepcopy(graph.state["claims"])
    assert description_job(graph.state, 1) is None
    packet, _, spec = description_job(graph.state, 1, rerun_id="a" * 32)
    result = dict(
        category="chair",
        description="Rechecked chair.",
        attributes=[],
        extent="partial",
        confidence="medium",
    )
    apply_result(graph, packet, result, spec)
    assert graph.state["claims"][: len(old_claims)] == old_claims
    assert (
        graph.state["objects"]["1"]["visual_description"]["request_id"]
        == packet["request_id"]
    )


def test_agent_threads_conversations_and_restart_are_role_isolated(tmp_path):
    calls = []

    def fake_client(messages, schema, **options):
        packet = json.loads(messages[-1]["content"][0]["text"])
        calls.append((threading.current_thread().name, messages))
        return {"role": packet["role"]}, {}

    agents = [
        Agent(role, tmp_path, client=fake_client) for role in ("describer", "connector")
    ]
    try:
        for agent in agents:
            packet = {
                "role": agent.role,
                "object_id": 1 if agent.role == "describer" else 2,
            }
            result, _ = agent.submit(packet, {}, tmp_path, {}).result(timeout=2)
            agent.accepted(packet, result)
        assert calls[0][0].startswith("qwen-describer") and calls[1][0].startswith(
            "qwen-connector"
        )
        assert (
            "object-describer" in calls[0][1][0]["content"]
            and "object-connector" in calls[1][1][0]["content"]
        )
    finally:
        for agent in agents:
            agent.close()
    for role, identity in [("describer", 1), ("connector", 2)]:
        agent = Agent(role, tmp_path, client=fake_client)
        try:
            assert agent.history[0]["packet"]["object_id"] == identity
        finally:
            agent.close()


def test_grounding_survives_sparse_producer_history(tmp_path):
    graph = graph_with_grounding(tmp_path)
    original = copy.deepcopy(graph.state["viewpoints"]["v"])
    sparse = {
        key: value
        for key, value in original.items()
        if key
        not in ("region_id", "object_boxes", "object_geometry", "camera_calibration")
    }
    sparse.update(object_boxes={}, object_geometry={})
    graph.ingest(event("observation", dict(objects=[], viewpoints=[sparse]), 4))
    current = graph.state["viewpoints"]["v"]
    for field in ("object_boxes", "object_geometry", "camera_calibration"):
        assert current[field] == original[field]


def test_chat_history_is_compact_but_saved_evidence_and_current_packet_remain_full(
    tmp_path,
):
    calls = []

    def client(messages, schema, **options):
        calls.append(messages)
        return {"choice": "none"}, {}

    agent = Agent("connector", tmp_path, client=client)
    try:
        old = dict(
            role="connector",
            request_id="old",
            objects=[dict(id=1), dict(id=2)],
            old_geometry="old-scene" * 10000,
        )
        agent.accepted(old, dict(choice="none"))
        current = dict(
            role="connector",
            request_id="current",
            objects=[dict(id=3), dict(id=4)],
            acquisition_geometry="current-scene",
        )
        agent.submit(current, {}, tmp_path, {}).result(timeout=2)
        assert json.loads(calls[0][1]["content"]) == dict(
            role="connector", request_id="old", object_ids=[1, 2]
        )
        assert json.loads(calls[0][-1]["content"][0]["text"]) == current
        assert json.loads(agent.file.read_bytes())["turns"][0]["packet"] == old
    finally:
        agent.close()
