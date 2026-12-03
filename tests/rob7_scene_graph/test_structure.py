import copy

import pytest
from rob7_scene_graph.adapters import observation
from rob7_scene_graph.engine import SceneGraph
from test_engine import BINDING, event, geometry, populated


def test_viewpoint_affiliation_and_representative_image_survive_replay(tmp_path):
    graph = populated(tmp_path)
    assert graph.state["viewpoints"]["v"]["region_id"] == "A"
    room = graph.state["regions"]["A"]
    assert room["representative_viewpoint_id"] == "v"
    assert room["representative_frame_blob"] == "a" * 64
    view = {k: v for k, v in graph.state["viewpoints"]["v"].items() if k != "region_id"}
    graph.ingest(event("observation", dict(objects=[], viewpoints=[view]), 3))
    assert SceneGraph(graph.path).state == graph.state


def test_observation_edge_preserves_acquisition_revision(tmp_path):
    graph = populated(tmp_path)
    view = dict(
        id="old-image",
        stamp_ns=1,
        camera_position=[0.5, 0.5, 0],
        observed_candidate_ids=[1],
        observed_object_revisions={"1": 1},
        frame_blob="c" * 64,
    )
    graph.ingest(event("observation", dict(objects=[], viewpoints=[view]), 3))
    obj = copy.deepcopy(graph.state["objects"]["1"])
    obj.update(position=[2.5, 0.5, 0], geometry_revision=2)
    graph.ingest(event("observation", dict(objects=[obj], viewpoints=[]), 4))
    edge = next(
        e
        for e in graph.state["edges"].values()
        if e["subject"] == "viewpoint:old-image"
        and e["predicate"] == "observed_candidate"
    )
    assert edge["observed_object_revision"] == 1
    assert edge["observed_stamp_ns"] == 1
    assert graph.state["objects"]["1"]["region_id"] == "B"


def test_interface_cannot_reference_retired_room(tmp_path):
    graph = populated(tmp_path)
    new = geometry()
    new["labels_rle"] = [[1, 8]]
    new["regions"] = new["regions"][:1]
    new["interfaces"] = []
    graph.ingest(event("geometry", new, 3))
    assert graph.state["regions"]["B"]["status"] == "retired"
    new["interfaces"] = [dict(regions=["A", "B"])]
    before = graph.path.read_bytes()
    with pytest.raises(ValueError):
        graph.ingest(event("geometry", new, 4))
    assert graph.path.read_bytes() == before


@pytest.mark.parametrize(
    "change", ["future_revision", "pose_mismatch", "reflection", "duplicate_id"]
)
def test_bad_view_measurements_roll_back(tmp_path, change):
    graph = populated(tmp_path)
    view = dict(
        id="bad", stamp_ns=3, camera_position=[0.5, 0.5, 0], observed_candidate_ids=[1]
    )
    if change == "future_revision":
        view["observed_object_revisions"] = {"1": 99}
    elif change == "duplicate_id":
        view["observed_candidate_ids"] = [1, 1]
    else:
        view["camera_pose_map"] = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
        if change == "reflection":
            view["camera_pose_map"][0] = -1
    before = graph.path.read_bytes()
    with pytest.raises(ValueError):
        graph.ingest(event("observation", dict(objects=[], viewpoints=[view]), 3))
    assert graph.path.read_bytes() == before


def test_memory_adapter_keeps_single_camera_pose_and_historical_evidence():
    matrix = [1, 0, 0, 0.5, 0, 1, 0, 0.5, 0, 0, 1, 0, 0, 0, 0, 1]
    snapshot = dict(
        binding=BINDING,
        last_stamp_ns=10,
        objects=[
            dict(
                id=1,
                position=[1, 2, 0],
                size=[0.2, 0.3, 0.4],
                geometry_revision=4,
                ambiguous=True,
            )
        ],
        frames={
            "v": dict(
                id="v",
                stamp_ns=2,
                acquisition_T_map_camera={"matrix": matrix},
                objects=[dict(id=1, geometry_revision=2)],
                blob="a" * 64,
                calibration=dict(
                    width=640, height=360, K=[100, 0, 320, 0, 100, 180, 0, 0, 1]
                ),
            )
        },
    )
    result = observation(snapshot)
    view = result["viewpoints"][0]
    assert (
        view["camera_pose_map"] == matrix and view["camera_calibration"]["width"] == 640
    )
    assert view["observed_object_revisions"] == {"1": 2}
    assert result["objects"][0]["upstream_ambiguous"] is True
    assert result["objects"][0]["size"] == [0.2, 0.3, 0.4]
    snapshot["frames"]["v"]["objects"][0]["id"] = 999
    with pytest.raises(ValueError):
        observation(snapshot)


def test_legacy_view_can_gain_missing_pose_but_known_pose_cannot_change(tmp_path):
    graph = populated(tmp_path)
    view = {k: v for k, v in graph.state["viewpoints"]["v"].items() if k != "region_id"}
    view["camera_pose_map"] = [1, 0, 0, 0.5, 0, 1, 0, 0.5, 0, 0, 1, 0, 0, 0, 0, 1]
    graph.ingest(event("observation", dict(objects=[], viewpoints=[view]), 3))
    assert graph.state["viewpoints"]["v"]["camera_pose_map"] == view["camera_pose_map"]
    view["camera_pose_map"][0] = -1
    view["camera_pose_map"][5] = -1
    with pytest.raises(ValueError):
        graph.ingest(event("observation", dict(objects=[], viewpoints=[view]), 4))


def test_remembered_target_accepts_a_farther_known_free_ring_only_when_allowed():
    import numpy as np, pytest
    from rob7_scene_graph.navigation import approach_pose
    cells = np.full((60, 60), -1)  # all unknown
    cells[:, :30] = 0              # known free on the left half only
    with pytest.raises(ValueError):
        approach_pose([4.0, 1.5], cells, 0.1, [0, 0, 0])            # 1 m ring is unknown: strict mode refuses
    pose = approach_pose([4.0, 1.5], cells, 0.1, [0, 0, 0], max_stand_off=3.5)  # wider rings reach the free half
    assert pose["x"] < 3.0
