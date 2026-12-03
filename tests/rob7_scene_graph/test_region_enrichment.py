import copy
import json
import time

import pytest
from jsonschema import ValidationError

from rob7_scene_graph.agents import Agent
from rob7_scene_graph.engine import SceneGraph
from rob7_scene_graph.pipeline import Pipeline
from rob7_scene_graph.region_enrichment import apply_region_result, region_job
from test_engine import event, geometry, populated as raw_populated
from test_agents import describe


def populated(tmp_path):
    graph = raw_populated(tmp_path)
    describe(graph, 1)
    return graph


VALUE = dict(
    category="living room",
    description="A partially visible living area.",
    confidence="medium",
)


def test_region_job_uses_own_camera_region_and_ignores_cross_room_object(tmp_path):
    graph = populated(tmp_path)
    assert region_job(graph.state, "B") is None  # B's object is seen from camera A
    packet, refs, spec = region_job(graph.state, "A")
    assert packet["role"] == "region_describer"
    assert refs == {}
    assert packet["context"]["mapped_candidates"] == 1
    assert [o["id"] for o in packet["context"]["objects"]] == [1]
    assert packet["context"]["objects"][0]["visual_description"]["category"] == "chair"
    assert "prior_semantics" not in packet["context"]


def test_region_summary_omits_structural_surfaces_and_keeps_functional_objects(tmp_path):
    graph = populated(tmp_path)
    sample = graph.state["objects"]["1"]
    categories = [
        "wooden floor", "white wall", "ceiling", "floor tiles", "smooth wooden surface",
        "floor lamp", "wall clock", "work surface", "countertop",
    ]
    for oid, category in enumerate(categories, 10):
        obj = copy.deepcopy(sample)
        obj["id"] = oid
        obj["visual_description"]["category"] = category
        obj["visual_description"]["request_id"] = f"describe:{oid}"
        graph.state["objects"][str(oid)] = obj
    packet, _, _ = region_job(graph.state, "A")
    selected = {o["visual_description"]["category"] for o in packet["context"]["objects"]}
    assert selected == {"chair", "floor lamp", "wall clock", "work surface", "countertop"}
    assert packet["context"]["mapped_candidates"] == 10
    assert packet["context"]["omitted_candidates"] == 5
    assert len(packet["inventory"]) == 10  # filtering does not discard mapped evidence


def test_surfaces_alone_do_not_trigger_a_room_function_guess(tmp_path):
    graph = populated(tmp_path)
    graph.state["objects"]["1"]["visual_description"]["category"] = "wooden floor"
    assert region_job(graph.state, "A") is None


def test_region_commit_only_adds_semantics_and_survives_restart(tmp_path):
    graph = populated(tmp_path)
    before = copy.deepcopy(graph.state)
    packet, _, spec = region_job(graph.state, "A")
    assert apply_region_result(graph, packet, VALUE, spec)
    assert graph.state["objects"] == before["objects"]
    assert graph.state["viewpoints"] == before["viewpoints"]
    assert graph.state["geometry"] == before["geometry"]
    assert graph.state["edges"] == before["edges"]
    assert (
        graph.state["regions"]["A"]["semantic_hypothesis"]["category"] == "living room"
    )
    assert region_job(graph.state, "A") is None
    reopened = SceneGraph(graph.path)
    assert reopened.state == graph.state and region_job(reopened.state, "A") is None
    assert not apply_region_result(graph, packet, VALUE, spec)
    assert region_job(graph.state, "A", "changed-rules") is not None


@pytest.mark.parametrize(
    "change", ["binding", "mask", "object", "description", "retire"]
)
def test_changed_dependencies_reject_inflight_region_patch(tmp_path, change):
    graph = populated(tmp_path)
    packet, _, spec = region_job(graph.state, "A")
    if change == "binding":
        graph.state["binding"]["map_epoch"] = "other"
    elif change == "mask":
        graph.state["regions"]["A"]["geometry_sha256"] = "f" * 64
    elif change == "object":
        graph.state["objects"]["1"]["region_id"] = "B"
    elif change == "description":
        graph.state["objects"]["1"]["visual_description"]["request_id"] = "changed"
    else:
        graph.state["regions"]["A"]["status"] = "retired"
    with pytest.raises(ValueError):
        apply_region_result(graph, packet, VALUE, spec)
    assert not any(c.get("agent") == "region_describer" for c in graph.state["claims"])


def test_unrelated_arrivals_rebase_and_new_image_gets_new_job(tmp_path):
    graph = populated(tmp_path)
    packet, _, spec = region_job(graph.state, "A")
    graph.ingest(event("observation", dict(objects=[], viewpoints=[]), 3))
    apply_region_result(graph, packet, VALUE, spec)
    newer = copy.deepcopy(graph.state["viewpoints"]["v"])
    newer.pop("region_id", None)
    newer.update(id="new-view", stamp_ns=4, frame_blob="c" * 64, sharpness=9999)
    graph.ingest(event("observation", dict(objects=[], viewpoints=[newer]), 4))
    # Explicitly exercise the producer/engine-selected representative.
    graph.state["regions"]["A"]["representative_viewpoint_id"] = "new-view"
    job = region_job(graph.state, "A")
    assert (
        job is None
    )  # room descriptions depend on objects, not camera-image replacement


def test_region_schema_disallows_object_or_geometry_updates(tmp_path):
    graph = populated(tmp_path)
    packet, _, spec = region_job(graph.state, "A")
    for extra in [
        dict(region_id="invented"),
        dict(position=[0, 0, 0]),
        dict(object_updates=[]),
    ]:
        with pytest.raises(ValidationError):
            apply_region_result(graph, packet, dict(VALUE, **extra), spec)


def test_automatic_pipeline_names_regions_without_manual_request_and_caches(
    tmp_path, monkeypatch
):
    graph = populated(tmp_path)
    graph.state["objects"]["1"]["crop_blobs"] = []  # isolate automatic region lane
    calls, reports = [], []
    monkeypatch.setattr("rob7_scene_graph.agents.images", lambda *args: [])

    def client(messages, schema, **options):
        calls.append(json.loads(messages[-1]["content"][0]["text"]))
        return VALUE, {}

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
        automatic=True,
        period_s=0,
        region_period_s=0,
    )
    try:
        pipeline.tick(False)
        assert not calls and not pipeline.pending
        deadline = time.monotonic() + 2
        while not reports and time.monotonic() < deadline:
            pipeline.tick(True)
            time.sleep(0.005)
        assert (
            reports[0]["agent"] == "region_describer"
            and reports[0]["status"] == "hypothesis_applied"
        )
        for _ in range(10):
            pipeline.tick(True)
        assert len(calls) == 1
        saved = list((tmp_path / "run/agents/region_describer/requests").glob("*.json"))
        assert (
            len(saved) == 1
            and json.loads(saved[0].read_bytes())["evidence_packet"]["region_id"] == "A"
        )
    finally:
        pipeline.close()


def test_region_mask_change_marks_name_historical_and_requeues(tmp_path):
    graph = populated(tmp_path)
    packet, _, spec = region_job(graph.state, "A")
    apply_region_result(graph, packet, VALUE, spec)
    updated = geometry()
    updated["labels_rle"] = [[1, 3], [2, 1], [1, 1], [0, 1], [2, 2]]
    updated["source_cutoff_ns"] = 3
    graph.ingest(event("geometry", updated, 3))
    assert graph.state["regions"]["A"]["semantic_hypothesis"]["status"] == "historical"
    assert region_job(graph.state, "A") is not None


def test_failed_region_job_is_not_automatically_retried(tmp_path, monkeypatch):
    graph = populated(tmp_path)
    reports, calls = [], []
    monkeypatch.setattr("rob7_scene_graph.agents.images", lambda *args: [])

    def client(*args, **kwargs):
        calls.append(1)
        raise TimeoutError("mock endpoint timeout")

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
        pipeline.request_regions("A")
        deadline = time.monotonic() + 2
        while not reports and time.monotonic() < deadline:
            pipeline.tick(True)
            time.sleep(0.005)
        assert reports[0]["status"] == "rejected"
        pipeline.request_regions("A")
        for _ in range(4):
            pipeline.tick(True)
        assert (
            len(calls) == 1 and not pipeline.regions_requested and not pipeline.pending
        )
    finally:
        pipeline.close()


def test_explicit_region_rerun_calls_model_again_and_keeps_both_results(
    tmp_path, monkeypatch
):
    graph = populated(tmp_path)
    calls, reports = [], []
    monkeypatch.setattr("rob7_scene_graph.agents.images", lambda *args: [])

    def client(messages, schema, **kw):
        calls.append(json.loads(messages[-1]["content"][0]["text"]))
        return (
            dict(
                VALUE,
                category="living room" if len(calls) == 1 else "mixed living area",
            ),
            {},
        )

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
        for expected in (1, 2):
            pipeline.request_regions("all", rerun=True)
            deadline = time.monotonic() + 2
            while (
                pipeline.regions_requested or pipeline.pending
            ) and time.monotonic() < deadline:
                pipeline.tick(True)
                time.sleep(0.005)
            assert len(calls) == expected and not pipeline.pending
        assert reports[0]["request_id"] != reports[1]["request_id"]
        assert all(":rerun:" in c["request_id"] for c in reports)
        assert (
            sum(c.get("agent") == "region_describer" for c in graph.state["claims"])
            == 2
        )
        assert (
            graph.state["regions"]["A"]["semantic_hypothesis"]["category"]
            == "mixed living area"
        )
        assert (
            len(
                list((tmp_path / "run/agents/region_describer/requests").glob("*.json"))
            )
            == 2
        )
        pipeline.request_regions("all")  # ordinary background/cache scan remains cheap
        pipeline.tick(True)
        assert len(calls) == 2 and not pipeline.regions_requested
    finally:
        pipeline.close()
