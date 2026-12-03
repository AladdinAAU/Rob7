import copy
import numpy as np
import pytest
from jsonschema import ValidationError
from rob7_scene_graph.functional import relation_job, apply_result
from rob7_scene_graph.region_enrichment import region_job, apply_region_result
from rob7_scene_graph.navigation import approach_pose
from test_agents import graph_with_grounding, describe


def setup_pair(tmp_path):
    g = graph_with_grounding(tmp_path)
    g.state["objects"]["2"]["position"] = [0.5, 0.5, 0]
    g._geometry_links(g.state)
    describe(g, 1)
    describe(g, 2)
    return g


def test_functional_connections_need_region_but_not_shared_view(tmp_path):
    g = setup_pair(tmp_path)
    g.state["viewpoints"] = {}
    p, refs, spec = relation_job(g.state, 1, 2)
    assert refs == {}
    value = dict(
        relations=[
            dict(
                subject_id=1,
                target_id=2,
                relation="can pour water into",
                confidence="medium",
            )
        ]
    )
    assert apply_result(g, p, value, spec)
    assert not apply_result(g, p, value, spec)
    e = next(
        e for e in g.state["edges"].values() if e.get("relation_kind") == "functional"
    )
    assert e["predicate"] == "can pour water into" and e["target"] == "object:2"
    g.state["objects"]["2"]["region_id"] = "B"
    assert relation_job(g.state, 1, 2) is None


@pytest.mark.parametrize("mutation", ["description", "membership", "mask"])
def test_stale_functional_results_rejected(tmp_path, mutation):
    g = setup_pair(tmp_path)
    p, refs, spec = relation_job(g.state, 1, 2)
    if mutation == "description":
        g.state["objects"]["1"]["visual_description"]["request_id"] = "new"
    elif mutation == "membership":
        g.state["objects"]["1"]["region_id"] = "B"
    else:
        g.state["regions"]["A"]["geometry_sha256"] = "changed"
    with pytest.raises(ValueError):
        apply_result(g, p, dict(relations=[]), spec)


def test_no_image_required_for_region_summary_and_new_description_requeues(tmp_path):
    g = setup_pair(tmp_path)
    g.state["viewpoints"] = {}
    p, refs, spec = region_job(g.state, "A")
    assert refs == {} and {o["id"] for o in p["context"]["objects"]} == {1, 2}
    apply_region_result(
        g,
        p,
        dict(
            category="mixed room",
            description="A partially observed mixed room.",
            confidence="low",
        ),
        spec,
    )
    assert region_job(g.state, "A") is None
    g.state["objects"]["1"]["visual_description"]["request_id"] = "new"
    g._geometry_links(g.state)
    assert g.state["regions"]["A"]["semantic_hypothesis"]["status"] == "historical"
    assert region_job(g.state, "A") is not None


def test_approach_never_uses_unknown_or_obstacle_cells():
    cells = np.zeros((100, 100), dtype=int)
    pose = approach_pose([5, 5], cells, 0.1, [0, 0, 0])
    assert abs(np.hypot(pose["x"] - 5, pose["y"] - 5) - 1) < 1e-8
    for value in (-1, 100):
        with pytest.raises(ValueError, match="no known-free"):
            approach_pose([5, 5], np.full((100, 100), value), 0.1, [0, 0, 0])


def test_functional_invalid_self_and_vague_relations_rejected(tmp_path):
    g = setup_pair(tmp_path)
    p, refs, spec = relation_job(g.state, 1, 2)
    for source, target, phrase in [
        (1, 1, "can pour into"),
        (1, 2, "can_fill"),
        (1, 999, "can pour into"),
    ]:
        with pytest.raises((ValueError, ValidationError)):
            apply_result(
                g,
                p,
                dict(
                    relations=[
                        dict(
                            subject_id=source,
                            target_id=target,
                            relation=phrase,
                            confidence="low",
                        )
                    ]
                ),
                spec,
            )


@pytest.mark.parametrize(
    "phrase",
    [
        "chair positioned near wooden table",  # exact real-model response
        "located beside", "can be placed on", "is adjacent to", "next to",
        "can be used alongside", "can be used with", "is associated with",
        "related_to",
    ],
)
def test_functional_rejects_spatial_or_vague_reply_without_commit(tmp_path, phrase):
    g = setup_pair(tmp_path)
    packet, _, spec = relation_job(g.state, 1, 2)
    before = copy.deepcopy(g.state)
    reply = dict(relations=[dict(
        subject_id=1, target_id=2, relation=phrase, confidence="medium"
    )])
    with pytest.raises(ValueError, match="spatial arrangement|too vague"):
        apply_result(g, packet, reply, spec)
    assert g.state == before  # no edge, accepted claim or revision for the bad reply
    assert reply["relations"][0]["relation"] == phrase  # preserve raw evidence


@pytest.mark.parametrize(
    "phrase", ["can pour water into", "provides seating at", "can illuminate"]
)
def test_functional_guard_preserves_descriptive_use_phrases(phrase):
    from rob7_scene_graph.functional import validate_relation_phrase

    validate_relation_phrase(phrase)


def test_batching_records_no_link_decisions_without_repeating_old_pairs(tmp_path):
    from rob7_scene_graph.functional import candidate_jobs

    g = setup_pair(tmp_path)
    jobs = list(candidate_jobs(g.state))
    assert len(jobs) == 1 and jobs[0][0]["anchor_id"] == 1
    apply_result(g, *[jobs[0][0], dict(relations=[]), jobs[0][2]])
    assert list(candidate_jobs(g.state)) == []
    g.state["objects"]["2"]["visual_description"]["request_id"] = "better-evidence"
    assert len(list(candidate_jobs(g.state))) == 1


def test_functional_result_survives_position_refinement(tmp_path):
    g = setup_pair(tmp_path)
    p, refs, spec = relation_job(g.state, 1, 2)
    g.state["objects"]["1"]["geometry_revision"] += 1
    g.state["objects"]["1"]["position"][0] += 0.01
    result = dict(
        relations=[
            dict(
                subject_id=1,
                target_id=2,
                relation="can pour water into",
                confidence="medium",
            )
        ]
    )
    assert apply_result(g, p, result, spec)
    g.state["objects"]["1"]["geometry_revision"] += 1
    g._geometry_links(g.state)
    assert any(
        e.get("relation_kind") == "functional" and e["status"] == "hypothesis"
        for e in g.state["edges"].values()
    )


def test_region_summary_survives_position_refinement(tmp_path):
    g = setup_pair(tmp_path)
    p, refs, spec = region_job(g.state, "A")
    g.state["objects"]["1"]["geometry_revision"] += 1
    g.state["objects"]["1"]["position"][0] += 0.01
    assert apply_region_result(
        g,
        p,
        dict(
            category="mixed room",
            description="Partially observed room.",
            confidence="medium",
        ),
        spec,
    )


def test_model_view_excludes_audit_inventory_and_evidence_hashes(tmp_path):
    import json
    from rob7_scene_graph.agents import model_view

    g = setup_pair(tmp_path)
    packet, _, _ = region_job(g.state, "A")
    view = model_view(packet)
    assert "inventory" not in view and "binding" not in view
    text = json.dumps(view)
    assert "request_id" not in text and "evidence_blob" not in text
    assert "category" in text and len(view["context"]["object_groups"]) == 2
    packet, _, _ = relation_job(g.state, 1, 2)
    view = model_view(packet)
    assert view["objects"][0]["id"] == 1
    assert "geometry_revision" not in json.dumps(view)
