import copy
import json
from pathlib import Path

import pytest
from jsonschema import ValidationError

from rob7_scene_graph.task_reasoning import (
    TaskReasoner,
    query,
    validate,
)


@pytest.fixture
def state():
    return json.loads(
        (Path(__file__).parent / "fixtures" / "task_graph.json").read_bytes()
    )


def decision(state, instruction, **limits):
    packet, _ = query(state, instruction, **limits)
    return validate(state, packet, packet["baseline"])


def test_known_relational_and_directed_targets(state):
    assert decision(state, "Find the chair")["outcome"] == "need_clarification"
    result = decision(state, "Find the chair beside the table")
    assert result["outcome"] == "target_selected" and result["candidate_id"] == 1
    assert result["relationship_ids"] == ["beside"]
    assert result["navigation_handoff"]["status"] == "blocked_dry_run"
    assert decision(state, "Find the chair on the table")["candidate_id"] == 1
    assert (
        decision(state, "Find the table on the chair")["outcome"] == "need_observation"
    )
    assert decision(state, "Find the table beside the chair")["candidate_id"] == 2


def test_absence_is_not_proof_and_unsupported_language(state):
    assert decision(state, "Find the elephant")["outcome"] == "not_found"
    assert (
        decision(state, "Bring me something useful")["outcome"] == "need_clarification"
    )
    assert decision(state, "Find the table", max_candidates=1)["candidate_id"] == 2
    assert (
        decision(state, "Find the chair", max_candidates=1)["outcome"]
        == "need_clarification"
    )


def test_detector_hint_cannot_override_visual_category(state):
    state["objects"]["2"]["detector_label"] = "pulpit"
    assert decision(state, "Find the pulpit")["outcome"] == "need_observation"
    assert decision(state, "Find the table")["candidate_id"] == 2
    assert (
        decision(state, "Find the chair beside the pulpit")["outcome"]
        == "need_observation"
    )


def test_candidate_index_mismatch_is_rejected(state):
    state["objects"]["2"]["id"] = 999
    with pytest.raises(ValueError, match="candidate IDs"):
        query(state, "Find the table")


@pytest.mark.parametrize(
    "change",
    ["historical", "ambiguous", "moving", "low", "description", "crop", "revision"],
)
def test_weak_or_stale_target_requests_observation(state, change):
    obj = state["objects"]["2"]
    if change in ("historical", "moving"):
        obj[change] = True
    elif change == "ambiguous":
        obj["upstream_ambiguous"] = True
    elif change == "low":
        obj["visual_description"]["confidence"] = "low"
    elif change == "description":
        obj["visual_description"]["status"] = "historical"
    elif change == "crop":
        obj["crop_blobs"] = []
    elif change == "revision":
        obj["geometry_revision"] += 1
    assert decision(state, "Find the table")["outcome"] == "need_observation"


@pytest.mark.parametrize(
    "change", ["status", "revision", "grounding", "description", "confidence"]
)
def test_invalid_relations_cannot_ground_selection(state, change):
    state["edges"].pop("on")
    edge = state["edges"]["beside"]
    if change == "status":
        edge["status"] = "historical"
    elif change == "revision":
        edge["object_revisions"]["1"] = 99
    elif change == "grounding":
        edge["evidence_ids"] = ["viewpoint:invented"]
    elif change == "description":
        edge["description_request_ids"][0] = "old"
    else:
        edge["confidence"] = "low"
    assert (
        decision(state, "Find the chair beside the table")["outcome"]
        == "need_observation"
    )


def test_model_cannot_invent_id_coordinates_success_or_hide_ambiguity(state):
    packet, _ = query(state, "Find the chair")
    for candidate in (1, 999):
        with pytest.raises(ValueError):
            validate(
                state,
                packet,
                dict(
                    outcome="target_selected", candidate_id=candidate, rationale="yes"
                ),
            )
    with pytest.raises(ValidationError):
        validate(state, packet, dict(packet["baseline"], x=1))
    with pytest.raises(ValidationError):
        validate(state, packet, dict(packet["baseline"], outcome="arrived"))


@pytest.mark.parametrize("change", ["binding", "silent_geometry", "removed"])
def test_inflight_updates_fail_closed(state, change):
    packet, _ = query(state, "Find the table")
    if change == "binding":
        state["binding"]["clock_epoch"] = "new"
    elif change == "revision":
        state["revision"] += 1
    elif change == "silent_geometry":
        state["objects"]["2"]["position"][0] += 1
    elif change == "relation":
        state["edges"]["beside"]["status"] = "historical"
    else:
        state["objects"].pop("2")
    with pytest.raises(ValueError, match="graph changed"):
        validate(state, packet, packet["baseline"])


def test_durable_offline_state_restart_and_no_graph_mutation(state, tmp_path):
    original = copy.deepcopy(state)
    reasoner = TaskReasoner(tmp_path)
    try:
        request = reasoner.submit(state, "Find the table")
        with pytest.raises(ValueError, match="busy"):
            reasoner.submit(state, "Find the chair")
        result = reasoner.finish(state)
        assert result["candidate_id"] == 2 and result["dry_run"]
    finally:
        reasoner.close()
    record = json.loads(next((tmp_path / "tasks").glob("*.json")).read_bytes())
    assert record["packet"]["request_id"] == request and record["status"] == "accepted"
    assert record["mode"] == "offline_rules" and state == original
    restarted = TaskReasoner(tmp_path)
    restarted.close()
    assert json.loads(next((tmp_path / "tasks").glob("*.json")).read_bytes()) == record


def test_recorded_historical_candidate_is_not_navigable():
    recorded = json.loads(
        (Path(__file__).parent / "fixtures/task_recorded_excerpt.json").read_bytes()
    )
    result = decision(recorded, "Find the stairs")
    assert result["outcome"] == "search_suggested" and result["candidate_id"] is None
    assert result["search_recommendation"]["verification_required"]


def test_task_queries_consume_enriched_region_names_and_membership(state):
    state["regions"] = {
        "region_01": dict(
            id="region_01",
            revision=1,
            status="geometric_proposal",
            geometry_sha256="a" * 64,
            semantic_hypothesis=dict(
                category="kitchen",
                status="hypothesis",
                confidence="medium",
                region_geometry_sha256="a" * 64,
            ),
        )
    }
    state["objects"]["2"]["region_id"] = "region_01"
    assert decision(state, "Find the table in the kitchen")["candidate_id"] == 2
    assert decision(state, "Find the table in region_01")["candidate_id"] == 2

    packet, _ = query(state, "Find the kitchen")
    assert packet["regions"][0]["semantic_hypothesis"]["category"] == "kitchen"
    assert packet["target_region_ids"] == ["region_01"]
    assert (
        packet["baseline"]["outcome"] == "need_observation"
    )  # no region navigation adapter
    assert (
        decision(state, "Find the table in the bathroom")["outcome"]
        == "need_observation"
    )
    state["regions"]["region_01"]["semantic_hypothesis"]["status"] = "historical"
    assert (
        decision(state, "Find the table in the kitchen")["outcome"]
        == "need_observation"
    )
    assert decision(state, "Find the table in region_01")["candidate_id"] == 2


def test_stale_match_is_explained_without_resending_old_image(state):
    state["objects"]["2"]["historical"] = True
    packet, _ = query(state, "Find the table")
    result = validate(state, packet, packet["baseline"])
    assert result["recorded_matches"][0]["id"] == 2
    assert "historical candidate" in result["rationale"]


def test_fridge_alias_is_matched_without_requiring_model_normalization(state):
    state["objects"]["2"]["visual_description"]["category"] = "refrigerator"
    assert decision(state, "Find the fridge")["candidate_id"] == 2
    assert decision(state, "Find the refrigerator")["candidate_id"] == 2


def test_unrelated_revision_does_not_cancel_target(state):
    packet, _ = query(state, "Find the table")
    state["revision"] += 1
    assert validate(state, packet, packet["baseline"])["candidate_id"] == 2


def test_instruction_properties_and_likely_rooms_are_separate(state):
    # A known object outside the suggested kitchen must remain discoverable.
    obj = state["objects"]["2"]
    obj["visual_description"].update(
        category="bottle", description="A bottle containing water."
    )
    intent = dict(
        target_type="object",
        target="bottle",
        predicate=None,
        reference=None,
        room=None,
        target_terms=["water"],
        likely_rooms=["kitchen"],
    )
    packet, _ = query(state, "Get a bottle of water", intent_override=intent)
    assert packet["baseline"]["candidate_id"] == 2
    obj["visual_description"]["description"] = "A bottle containing oil."
    packet, _ = query(state, "Get a bottle of water", intent_override=intent)
    assert packet["match_count"] == 0
    assert packet["baseline"]["candidate_id"] is None


def test_empty_water_bottle_does_not_satisfy_water_contents(state):
    obj = state["objects"]["2"]
    obj["visual_description"].update(
        category="bottle", description="An empty water bottle."
    )
    intent = dict(
        target_type="object",
        target="bottle",
        predicate=None,
        reference=None,
        room=None,
        target_terms=["water"],
    )
    packet, _ = query(state, "Get water", intent_override=intent)
    assert packet["baseline"]["candidate_id"] is None


def test_live_observation_count_does_not_invalidate_selected_object(state):
    state["objects"]["2"]["n_obs"] = 5
    packet, _ = query(state, "Find the table")
    state["objects"]["2"]["n_obs"] = 6
    state["revision"] += 1
    assert validate(state, packet, packet["baseline"])["candidate_id"] == 2


def test_republished_same_room_mask_does_not_invalidate_task(state):
    state["regions"] = {
        "A": dict(
            id="A",
            geometry_sha256="mask1",
            status="geometric_proposal",
            stamp_ns=10,
            revision=1,
        )
    }
    state["objects"]["2"]["region_id"] = "A"
    packet, _ = query(state, "Find the table")
    state["regions"]["A"]["stamp_ns"] = 20
    state["regions"]["A"]["revision"] = 2
    assert validate(state, packet, packet["baseline"])["candidate_id"] == 2


def test_fresh_crop_association_survives_scene_image_deduplication(state):
    from rob7_scene_graph.task_reasoning import fresh_object_observation

    obj = state["objects"]["2"]
    crop = obj["crop_observations"][0]
    crop.update(
        geometry_revision=obj["geometry_revision"],
        stamp_ns=100,
        observation_id="new-acquisition",
    )
    assert fresh_object_observation(state, obj, 90)
    assert not fresh_object_observation(state, obj, 101)
    crop["geometry_revision"] += 1
    assert not fresh_object_observation(state, obj, 90)


def test_task_rebases_to_new_grounded_position(state):
    packet, _ = query(state, "Find the table")
    obj = state["objects"]["2"]
    obj["geometry_revision"] += 1
    obj["position"][0] += 0.01
    fresh = copy.deepcopy(
        next(
            v
            for v in state["viewpoints"].values()
            if "2" in v.get("observed_object_revisions", {})
        )
    )
    fresh["frame_blob"] = "e" * 64
    fresh["observed_object_revisions"]["2"] = obj["geometry_revision"]
    state["viewpoints"]["new-acquisition"] = fresh
    obj["crop_observations"].append(
        dict(blob=obj["visual_description"]["evidence_blob"], frame_blob="e" * 64)
    )
    result = validate(state, packet, packet["baseline"])
    assert result["target_position"] == obj["position"]
    assert result["target_geometry_revision"] == obj["geometry_revision"]


def test_indirect_goal_retrieves_historical_helper_without_claiming_contents(state):
    obj = state["objects"]["2"]
    obj["visual_description"].update(
        category="refrigerator", description="A metallic refrigerator.", extent="whole"
    )
    obj.update(historical=True, upstream_ambiguous=True)
    intent = dict(
        target_type="object",
        target="food",
        predicate=None,
        reference=None,
        room=None,
        target_terms=[],
        search_targets=["refrigerator"],
        likely_rooms=["kitchen"],
    )
    packet, refs = query(state, "I am hungry", intent_override=intent)
    assert packet["match_count"] == 0 and packet["search_candidate_ids"] == [2]
    result = validate(state, packet, packet["baseline"])
    assert (
        result["outcome"] == "search_suggested" and result["search_candidate_id"] == 2
    )
    assert result["candidate_id"] is None and result["target_position"] is None
    assert result["search_recommendation"]["category"] == "refrigerator"
    assert "historical candidate" in result["search_recommendation"]["issues"]
    with pytest.raises(ValueError):
        validate(
            state,
            packet,
            dict(
                outcome="target_selected",
                candidate_id=2,
                search_candidate_id=None,
                rationale="Food is there.",
            ),
        )
    with pytest.raises(ValueError):
        validate(
            state,
            packet,
            dict(
                outcome="search_suggested",
                candidate_id=None,
                search_candidate_id=999,
                rationale="Inspect it.",
            ),
        )


def test_helper_does_not_become_confirmed_requested_item(state):
    obj = state["objects"]["2"]
    obj["visual_description"].update(category="refrigerator", extent="whole")
    intent = dict(
        target_type="object",
        target="food",
        predicate=None,
        reference=None,
        room=None,
        search_targets=["refrigerator"],
    )
    packet, _ = query(state, "Get food", intent_override=intent)
    result = validate(state, packet, packet["baseline"])
    assert result["outcome"] == "search_suggested" and result["candidate_id"] is None


def test_search_cannot_invent_missing_helper(state):
    intent = dict(
        target_type="object",
        target="food",
        predicate=None,
        reference=None,
        room=None,
        search_targets=["refrigerator"],
    )
    packet, _ = query(state, "Get food", intent_override=intent)
    assert (
        packet["search_candidate_ids"] == []
        and packet["baseline"]["outcome"] == "not_found"
    )




def test_update_after_submit_fails_closed(state, tmp_path):
    reasoner = TaskReasoner(tmp_path)
    try:
        reasoner.submit(state, "Find the table")
        state["objects"]["2"]["position"][0] += 1
        assert reasoner.finish(state)["status"] == "rejected"
    finally:
        reasoner.close()
