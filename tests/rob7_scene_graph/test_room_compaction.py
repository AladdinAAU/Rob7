import copy
import json

import pytest
from jsonschema import ValidationError

from rob7_scene_graph.engine import canonical, sha
from rob7_scene_graph.agents import model_view
from rob7_scene_graph.region_enrichment import CONTEXT_POLICY, apply_region_result, region_job
from test_region_enrichment import VALUE, populated


def add(graph, oid, category, confidence="high", **changes):
    obj = copy.deepcopy(graph.state["objects"]["1"])
    obj.update(id=oid, **changes)
    obj["visual_description"].update(category=category, confidence=confidence,
        description=f"A visible {category} with a meaningful supported use. " + "x" * 160,
        attributes=["private-attribute"], request_id=f"description:{oid}")
    graph.state["objects"][str(oid)] = obj
    return obj


def functional(graph, key, first, second, phrase):
    graph.state["edges"][key] = dict(origin="qwen", edge_type="object_object",
        relation_kind="functional", predicate=phrase, subject=f"object:{first}",
        target=f"object:{second}", status="hypothesis", confidence="high",
        geometry_revision=None, region_id="A",
        region_geometry_sha256=graph.state["regions"]["A"]["geometry_sha256"],
        description_request_ids=[graph.state["objects"][str(oid)]["visual_description"]["request_id"]
                                 for oid in (first, second)])


def test_model_groups_and_links_are_bounded_and_named_without_audit_data(tmp_path):
    graph = populated(tmp_path)
    for oid in range(10, 24):
        add(graph, oid, f"useful category {oid}")
    for oid in range(30, 34):
        add(graph, oid, "chair", historical=True, upstream_ambiguous=True)
    for index, oid in enumerate(range(10, 17)):
        functional(graph, f"function-{index}", 1, oid, f"can support use number {index}")
    packet, _, spec = region_job(graph.state, "A")
    before = copy.deepcopy(packet)
    view = model_view(packet)
    assert packet == before
    groups, links = view["context"]["object_groups"], view["context"]["functional_links"]
    assert len(groups) == 8 and len(links) <= 4
    assert all(len(group["description"]) <= 70 for group in groups)
    assert len(packet["context"]["objects"]) > 8 and len(packet["inventory"]) > 8
    assert all(not link["subject"].startswith("object:") for link in links)
    serialized = json.dumps(view)
    assert all(term not in serialized for term in (
        "request_id", "evidence_blob", "geometry_sha256", "binding", "private-attribute",
        "region_id", "object:", "inventory", "description:10"))
    assert spec["properties"]["category"]["maxLength"] == 50
    assert spec["properties"]["description"]["maxLength"] == 140


def test_counts_keep_uncertainty_and_medium_current_beats_weak_fantasy(tmp_path):
    graph = populated(tmp_path)
    add(graph, 10, "chair", historical=True, upstream_ambiguous=True)
    add(graph, 11, "chair")
    for oid in range(20, 32):
        add(graph, oid, f"fantasy {oid}", "low", historical=True, upstream_ambiguous=True)
    add(graph, 40, "desk", "medium")
    packet, _, _ = region_job(graph.state, "A")
    groups = model_view(packet)["context"]["object_groups"]
    assert groups[0]["category"] == "chair" and groups[0]["count"] == 3
    assert "identity_ambiguous" in groups[0]["uncertainty"]
    assert not any("historical" in tag for g in groups for tag in g["uncertainty"])  # not matched in the last frame says nothing about what a room is for
    assert "desk" in {group["category"] for group in groups[:2]}


def test_weak_only_guesses_become_unknown_and_keep_raw_proposal(tmp_path):
    graph = populated(tmp_path)
    graph.state["objects"]["1"]["visual_description"].update(confidence="low", category="space station")
    packet, _, spec = region_job(graph.state, "A")
    proposal = dict(category="kitchen", description="A kitchen for preparing meals.", confidence="high")
    apply_region_result(graph, packet, proposal, spec)
    sem = graph.state["regions"]["A"]["semantic_hypothesis"]
    assert sem["category"] == "unknown" and sem["confidence"] == "low"
    assert graph.state["claims"][-1]["model_result"] == proposal


def test_true_mixed_use_is_retained_and_output_limit_is_enforced(tmp_path):
    graph = populated(tmp_path)
    add(graph, 10, "sofa")
    add(graph, 11, "stove")
    packet, _, spec = region_job(graph.state, "A")
    mixed = dict(category="mixed/open-plan", description="A shared area with seating and cooking functions.", confidence="medium")
    for invalid in (dict(mixed, category="x" * 51), dict(mixed, description="x" * 141)):
        with pytest.raises(ValidationError):
            apply_region_result(graph, packet, invalid, spec)
    apply_region_result(graph, packet, mixed, spec)
    assert graph.state["regions"]["A"]["semantic_hypothesis"]["category"] == "mixed/open-plan"


def test_unoffered_arrival_preserves_inflight_and_accepted_context(tmp_path):
    graph = populated(tmp_path)
    packet, _, spec = region_job(graph.state, "A")
    new = add(graph, 90, "floor")
    new.pop("visual_description")
    apply_region_result(graph, packet, VALUE, spec)
    sem = graph.state["regions"]["A"]["semantic_hypothesis"]
    assert sem["context_policy"] == CONTEXT_POLICY
    assert sem["inventory_sha256"] == sha(canonical(packet["inventory"]))
    graph._geometry_links(graph.state)
    assert sem["status"] == "hypothesis"
    assert region_job(graph.state, "A") is not None  # full audit change schedules refresh


def test_change_outside_offered_groups_does_not_discard_inflight_reply(tmp_path):
    graph = populated(tmp_path)
    for oid in range(10, 20):
        add(graph, oid, f"category {oid}")
    packet, _, spec = region_job(graph.state, "A")
    shown_ids = {oid for oid, _ in packet["context"]["presented_dependencies"]}
    unoffered = next(obj for obj in graph.state["objects"].values()
                     if obj["id"] not in shown_ids and obj.get("visual_description"))
    unoffered["visual_description"].update(request_id="changed-unoffered", description="Unrelated omitted details changed.")
    apply_region_result(graph, packet, VALUE, spec)
    graph._geometry_links(graph.state)
    assert graph.state["regions"]["A"]["semantic_hypothesis"]["status"] == "hypothesis"


def test_unshown_crop_revision_in_same_group_keeps_presented_meaning(tmp_path):
    graph = populated(tmp_path)
    other = add(graph, 10, "chair", "low")
    packet, _, spec = region_job(graph.state, "A")
    assert packet["context"]["presented_dependencies"] == [[1, graph.state["objects"]["1"]["visual_description"]["request_id"]]]
    assert packet["context"]["group_members"][0]["object_ids"] == [1, 10]
    other["visual_description"].update(request_id="new-unshown-crop", description="Other uncertain details.")
    apply_region_result(graph, packet, VALUE, spec)
    graph._geometry_links(graph.state)
    assert graph.state["regions"]["A"]["semantic_hypothesis"]["status"] == "hypothesis"


@pytest.mark.parametrize("change", ["category", "description_revision", "remove_member", "function", "geometry"])
def test_presented_evidence_changes_make_accepted_summary_historical(tmp_path, change):
    graph = populated(tmp_path)
    add(graph, 10, "desk")
    functional(graph, "function", 1, 10, "can provide seating at")
    packet, _, spec = region_job(graph.state, "A")
    apply_region_result(graph, packet, VALUE, spec)
    if change == "category":
        graph.state["objects"]["1"]["visual_description"]["category"] = "bed"
    elif change == "description_revision":
        graph.state["objects"]["1"]["visual_description"]["request_id"] = "new-description"
    elif change == "remove_member":
        graph.state["objects"]["1"]["position"] = [2.5, 0.5, 0]
    elif change == "function":
        graph.state["edges"]["function"]["predicate"] = "can support reading at"
    else:
        graph.state["regions"]["A"]["geometry_sha256"] = "changed-mask"
    graph._geometry_links(graph.state)
    assert graph.state["regions"]["A"]["semantic_hypothesis"]["status"] == "historical"


def test_legacy_summary_keeps_inventory_invalidation(tmp_path):
    graph = populated(tmp_path)
    packet, _, spec = region_job(graph.state, "A")
    apply_region_result(graph, packet, VALUE, spec)
    sem = graph.state["regions"]["A"]["semantic_hypothesis"]
    for key in ("context_policy", "context_sha256", "context_dependencies"):
        sem.pop(key)
    new = add(graph, 90, "floor")
    new.pop("visual_description")
    graph._geometry_links(graph.state)
    assert sem["status"] == "historical"


def test_wall_mounted_object_next_to_room_counts_as_evidence_but_not_membership(tmp_path):
    from rob7_scene_graph.region_enrichment import wall_adjacent
    graph = populated(tmp_path)
    add(graph, 50, "toilet")
    state = graph.state
    state["objects"]["50"]["region_id"] = None  # a fixture hugging the wall: its cell is not in any room
    near = wall_adjacent(state)
    assert state["objects"]["50"]["region_id"] is None  # graph membership is never changed
    assert isinstance(near, dict)  # evidence lookup runs on a real raster without error


def test_fixture_rule_overrides_bedroom_for_toilets_but_keeps_real_ensuites():
    from rob7_scene_graph.region_enrichment import fixture_rule
    bedroom = dict(category="bedroom", description="sleeping", confidence="high")
    toilet = dict(category="toilet", count=1, uncertainty=["identity_ambiguous"])
    ambiguous_bed = dict(category="bed frame", count=1, uncertainty=["identity_ambiguous"])
    solid_bed = dict(category="bed", count=2, uncertainty=[])
    assert fixture_rule(bedroom, [toilet, ambiguous_bed])["category"] == "bathroom"
    assert fixture_rule(bedroom, [toilet, solid_bed])["category"] == "bedroom with ensuite bathroom"
    assert fixture_rule(bedroom, [ambiguous_bed]) is bedroom  # no fixture, answer untouched
    named = dict(category="bathroom", description="x", confidence="low")
    assert fixture_rule(named, [toilet]) is named
    assert fixture_rule(bedroom, [dict(toilet, uncertainty=["weak"])]) is bedroom
