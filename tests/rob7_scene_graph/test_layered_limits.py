"""Independent acceptance checks for the staged compact task-reasoning path.

Run with staged rob7_scene_graph on PYTHONPATH. Only injected model clients and
temporary task records are used; no inference endpoint or motion is invoked.
"""
import copy
import json
from pathlib import Path
import threading
import time

import pytest

from rob7_scene_graph.task_reasoning import TaskReasoner


FIXTURE = Path(__file__).parent / "fixtures" / "task_graph.json"


@pytest.fixture
def graph():
    state = json.loads(FIXTURE.read_text())
    for obj in state["objects"].values():
        obj["visual_description"].setdefault("extent", "whole")
    return state


def route(target, *, props=(), helpers=(), rooms=(), within=None, relation=()):
    return dict(target=target, props=list(props), helpers=list(helpers),
                rooms=list(rooms), within=within, relation=list(relation))


class ModelSpy:
    def __init__(self, routed, choice=None):
        self.routed = routed
        self.choice = choice
        self.calls = []

    def __call__(self, messages, schema, **options):
        current = messages[-1]["content"]
        if isinstance(current, list):
            current = next(part["text"] for part in current if part["type"] == "text")
        packet = json.loads(current)
        self.calls.append(dict(packet=copy.deepcopy(packet), messages=copy.deepcopy(messages),
                               schema=copy.deepcopy(schema), options=copy.deepcopy(options)))
        if packet["stage"] == "route_goal":
            return copy.deepcopy(self.routed), {}
        assert packet["stage"] == "choose_candidate"
        return dict(choice=self.choice), {}


def decide(reasoner, graph, instruction):
    intent, _ = reasoner.interpret_instruction(graph, instruction)
    reasoner.submit(graph, instruction, use_model=True, intent_override=intent)
    end = time.monotonic() + reasoner.reasoning_budget_s + 1
    while True:
        result = reasoner.finish(graph)
        if result is not None:
            return result
        assert time.monotonic() < end, "compact reasoner failed to return within its budget"
        time.sleep(.005)


def test_unique_supported_explicit_find_is_model_free(graph, tmp_path):
    spy = ModelSpy(route("table"), 2)
    reasoner = TaskReasoner(tmp_path, client=spy)
    try:
        result = decide(reasoner, graph, "Find the table")
        assert result["outcome"] == "target_selected" and result["candidate_id"] == 2
        assert not spy.calls
        assert result["target_position"] == graph["objects"]["2"]["position"]
        assert result["dry_run"] is True
    finally:
        reasoner.close()


@pytest.mark.parametrize("defect", ["historical", "ambiguous", "stale_geometry", "crop", "weak", "position"])
def test_fast_path_cannot_promote_unsupported_target(graph, tmp_path, defect):
    obj = graph["objects"]["2"]
    if defect == "historical": obj["historical"] = True
    elif defect == "ambiguous": obj["upstream_ambiguous"] = True
    elif defect == "stale_geometry": obj["geometry_revision"] += 1
    elif defect == "crop": obj["crop_blobs"] = []
    elif defect == "weak": obj["visual_description"]["confidence"] = "low"
    else: obj["position"] = None
    spy = ModelSpy(route("table"), 2)
    reasoner = TaskReasoner(tmp_path, client=spy)
    try:
        result = decide(reasoner, graph, "Find the table")
        assert result.get("outcome") != "target_selected"
        assert result.get("target_position") is None
        assert len(spy.calls) <= 2
    finally:
        reasoner.close()


def test_food_search_helper_is_not_detected_food(graph, tmp_path):
    obj = graph["objects"]["2"]
    obj["visual_description"].update(category="refrigerator", description="A metallic refrigerator; contents are not visible.")
    obj["historical"] = True
    obj["upstream_ambiguous"] = True
    obj["region_id"] = None
    spy = ModelSpy(route("food", helpers=["refrigerator"]), 2)
    reasoner = TaskReasoner(tmp_path, client=spy)
    try:
        result = decide(reasoner, graph, "I am hungry; let's get food.")
        assert result["outcome"] == "search_suggested"
        assert result["candidate_id"] is None and result["search_candidate_id"] == 2
        assert result["target_position"] is None
        assert result["search_recommendation"]["region_id"] is None
        assert result["search_recommendation"]["verification_required"] is True
        assert "food" in result["reply"].lower()
        assert not any(term in result["reply"].lower() for term in ("found food", "contains food"))
        assert [call["packet"]["stage"] for call in spy.calls] == ["route_goal", "choose_candidate"]
        assert all(len(call["messages"]) == 2 for call in spy.calls)
        assert spy.calls[0]["options"]["max_tokens"] <= 112
        assert spy.calls[1]["options"]["max_tokens"] <= 24
        assert "known_categories" not in spy.calls[0]["packet"]
    finally:
        reasoner.close()


def test_empty_bottle_cannot_satisfy_explicit_water_content(graph, tmp_path):
    graph["objects"]["2"]["visual_description"].update(
        category="bottle", attributes=["empty"], description="An empty bottle with no water.")
    spy = ModelSpy(route("bottle", props=["water"]), 2)
    reasoner = TaskReasoner(tmp_path, client=spy)
    try:
        result = decide(reasoner, graph, "I need a bottle of water.")
        assert result.get("outcome") != "target_selected"
        assert result.get("target_position") is None
        assert len(spy.calls) <= 2
    finally:
        reasoner.close()


def test_target_contents_do_not_become_requirements_on_search_helper(graph, tmp_path):
    graph["objects"]["2"]["visual_description"].update(
        category="refrigerator", description="A refrigerator; its contents are unknown.")
    spy = ModelSpy(route("bottle", props=["water"], helpers=["refrigerator"]), 2)
    reasoner = TaskReasoner(tmp_path, client=spy)
    try:
        result = decide(reasoner, graph, "I need a bottle of water.")
        assert result["outcome"] == "search_suggested"
        assert result["candidate_id"] is None and result["search_candidate_id"] == 2
        assert result["target_position"] is None
        assert result["search_recommendation"]["verification_required"] is True
    finally:
        reasoner.close()


def test_router_cannot_drop_positive_requested_water_content(graph, tmp_path):
    graph["objects"]["2"]["visual_description"].update(
        category="bottle", attributes=["empty"], description="An empty bottle with no water.")
    spy = ModelSpy(route("bottle", props=[]), 2)
    reasoner = TaskReasoner(tmp_path, client=spy)
    try:
        result = decide(reasoner, graph, "I need a bottle of water.")
        assert len(spy.calls) >= 1 and spy.calls[0]["packet"]["stage"] == "route_goal"
        assert "water" in result["intent"]["target_terms"]
        assert result.get("outcome") != "target_selected"
        assert result.get("target_position") is None
    finally:
        reasoner.close()


def test_router_cannot_drop_explicit_room_from_natural_request(graph, tmp_path):
    graph["regions"] = {
        name: dict(id=name, status="active", geometry_sha256=name,
                   semantic_hypothesis=dict(status="hypothesis", category=name,
                                            confidence="medium", region_geometry_sha256=name,
                                            description="A " + name + "."))
        for name in ("kitchen", "bedroom")
    }
    graph["objects"]["2"]["region_id"] = "bedroom"
    graph["objects"]["2"]["visual_description"].update(category="bottle", description="A bottle.")
    spy = ModelSpy(route("bottle", within=None), 2)
    reasoner = TaskReasoner(tmp_path, client=spy)
    try:
        result = decide(reasoner, graph, "I want a bottle in the kitchen.")
        assert len(spy.calls) >= 1 and spy.calls[0]["packet"]["stage"] == "route_goal"
        assert result["intent"]["room"] == "kitchen"
        assert result.get("candidate_id") is None and result.get("search_candidate_id") is None
        assert result.get("target_position") is None
    finally:
        reasoner.close()


def test_selector_cannot_invent_candidate_id(graph, tmp_path):
    graph["objects"]["2"]["visual_description"].update(category="refrigerator")
    spy = ModelSpy(route("food", helpers=["refrigerator"]), 999)
    reasoner = TaskReasoner(tmp_path, client=spy)
    try:
        result = decide(reasoner, graph, "I am hungry")
        assert result.get("candidate_id") is None
        assert result.get("search_candidate_id") is None
        assert result.get("outcome") != "target_selected"
        assert len(spy.calls) <= 2
    finally:
        reasoner.close()


def test_router_timeout_returns_within_instruction_budget(graph, tmp_path):
    entered, release = threading.Event(), threading.Event()

    def blocked_client(messages, schema, **options):
        entered.set()
        release.wait(3)
        return route("food", helpers=["refrigerator"]), {}

    reasoner = TaskReasoner(tmp_path, client=blocked_client, reasoning_budget_s=1.25)
    started = time.monotonic()
    try:
        result = decide(reasoner, graph, "I am hungry")
        elapsed = time.monotonic() - started
        assert entered.is_set()
        assert elapsed < 1.7
        assert result.get("outcome") in ("need_clarification", "need_observation")
        assert result.get("candidate_id") is None and result.get("target_position") is None
        assert result.get("reply")
    finally:
        release.set()
        reasoner.close()


def test_explicit_room_does_not_admit_unknown_membership(graph, tmp_path):
    graph["objects"]["2"].update(region_id=None)
    graph["objects"]["2"]["visual_description"].update(category="refrigerator")
    spy = ModelSpy(route("food", helpers=["refrigerator"], within="kitchen"), 2)
    reasoner = TaskReasoner(tmp_path, client=spy)
    try:
        result = decide(reasoner, graph, "Look for food in the kitchen")
        assert result.get("search_candidate_id") is None
        assert result.get("target_position") is None
    finally:
        reasoner.close()


def test_router_cannot_turn_negative_property_into_positive_target(graph, tmp_path):
    graph["objects"]["2"]["visual_description"].update(
        category="bottle", attributes=["red"], description="A red bottle.")
    # Simulate a schema-valid but semantically wrong normalization.
    spy = ModelSpy(route("bottle", props=["red"]), 2)
    reasoner = TaskReasoner(tmp_path, client=spy)
    try:
        result = decide(reasoner, graph, "I need a bottle that is not red.")
        assert result.get("outcome") != "target_selected"
        assert result.get("target_position") is None
    finally:
        reasoner.close()


def test_current_state_change_invalidates_fast_path_selection(graph, tmp_path):
    spy = ModelSpy(route("table"), 2)
    reasoner = TaskReasoner(tmp_path, client=spy)
    try:
        intent, _ = reasoner.interpret_instruction(graph, "Find the table")
        reasoner.submit(graph, "Find the table", use_model=True, intent_override=intent)
        graph["objects"]["2"]["position"] = [200, 0, 0]  # changed bytes under same revision
        result = reasoner.finish(graph)
        assert result is not None
        assert result.get("outcome") != "target_selected"
        assert result.get("target_position") is None
    finally:
        reasoner.close()


def test_model_context_is_bounded_and_omits_audit_only_payload(graph, tmp_path):
    graph["regions"] = {
        "r" + str(i): dict(
            id="r" + str(i), status="active", geometry_sha256=str(i),
            semantic_hypothesis=dict(status="hypothesis", region_geometry_sha256=str(i),
                                     category="kitchen", confidence="medium",
                                     description="Storage and food preparation. " * 40))
        for i in range(1, 13)
    }
    template = copy.deepcopy(graph["objects"]["2"])
    graph["objects"] = {}
    for i, oid in enumerate([2] + list(range(10, 40))):
        obj = copy.deepcopy(template)
        obj.update(id=oid, region_id="r" + str(i % 12 + 1))
        obj["visual_description"].update(category="refrigerator", description="A refrigerator. " * 80)
        graph["objects"][str(oid)] = obj
        graph["viewpoints"]["view"]["observed_object_revisions"][str(oid)] = 1
        graph["viewpoints"]["view"]["object_boxes"][str(oid)] = [0, 0, 10, 10]
    graph["edges"] = {
        str(oid).zfill(64): dict(edge_type="object_object", subject="object:2",
                              target="object:" + str(oid), predicate="can store food in",
                              relation_kind="functional", status="hypothesis", confidence="medium")
        for oid in range(10, 30)
    }
    spy = ModelSpy(route("food", helpers=["refrigerator"]), 2)
    reasoner = TaskReasoner(tmp_path, client=spy)
    try:
        decide(reasoner, graph, "I am hungry")
        assert len(spy.calls) == 2
        routed, selected = [call["packet"] for call in spy.calls]
        assert len(routed["rooms"]) <= 8
        assert all(len(room["description"]) <= 100 and len(room["category_hints"]) <= 4
                   for room in routed["rooms"])
        assert len(selected["candidates"]) <= 6 and len(selected["connections"]) <= 6
        assert all(len(obj["description"]) <= 100 for obj in selected["candidates"])
        assert all("id" not in edge and "status" not in edge for edge in selected["connections"])
        assert "request_id" not in routed and "request_id" not in selected
        assert "known_categories" not in routed
        assert all(len(call["messages"]) == 2 for call in spy.calls)
    finally:
        reasoner.close()
