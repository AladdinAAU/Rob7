import copy
import math

import numpy as np
import pytest
from rob7_scene_graph.engine import SceneGraph, encode_labels, membership, raster

BINDING = dict(
    robot_id="r",
    map_id="m",
    map_epoch="e",
    localization_revision="l",
    clock_domain="sim",
    clock_epoch="c",
)


def geometry():
    return dict(
        grid=dict(shape=[2, 4], origin=[0, 0, 0], resolution=1),
        labels_rle=encode_labels(np.array([[1, 1, 2, 2], [1, 0, 2, 2]])),
        regions=[
            dict(
                id="A",
                display_id=1,
                area_m2=3,
                status="geometric_proposal_requires_review",
            ),
            dict(
                id="B",
                display_id=2,
                area_m2=4,
                status="geometric_proposal_requires_review",
            ),
        ],
        interfaces=[dict(regions=["A", "B"])],
        scope="prefix",
        source_cutoff_ns=1,
    )


def event(kind, payload, n=1):
    return dict(
        event_id=str(n),
        stamp_ns=n,
        binding=copy.deepcopy(BINDING),
        kind=kind,
        payload=payload,
    )


def populated(tmp_path):
    g = SceneGraph(tmp_path / "graph.json")
    g.ingest(event("geometry", geometry()))
    objects = [
        dict(
            id=1,
            position=[0.5, 0.5, 0],
            geometry_revision=1,
            crop_blobs=["b" * 64],
            detector_label="wrong",
        ),
        dict(id=2, position=[2.5, 0.5, 0], geometry_revision=1, crop_blobs=[]),
    ]
    views = [
        dict(
            id="v",
            stamp_ns=2,
            camera_position=[0.5, 0.5, 0],
            observed_candidate_ids=[1, 2],
            frame_blob="a" * 64,
        )
    ]
    g.ingest(event("observation", dict(objects=objects, viewpoints=views), 2))
    return g


def test_geometric_graph_exists_without_model_and_restarts(tmp_path):
    g = populated(tmp_path)
    assert (
        len(g.state["regions"]) == 2
        and len(g.state["objects"]) == 2
        and len(g.state["viewpoints"]) == 1
    )
    assert sum(e["predicate"] == "in_region" for e in g.state["edges"].values()) == 3
    assert (
        sum(e["predicate"] == "observed_candidate" for e in g.state["edges"].values())
        == 2
    )
    assert (
        sum(e["predicate"] == "candidate_interface" for e in g.state["edges"].values())
        == 1
    )
    assert g.state["claims"] == [] and SceneGraph(g.path).state == g.state


def test_raster_exact_membership_unknown_and_rotation():
    geom = geometry()
    labels = raster(geom)
    assert membership([0.5, 0.5, 0], geom, labels) == "A"
    assert membership([1.5, 0.5, 0], geom, labels) is None
    assert membership([-0.01, 0, 0], geom, labels) is None
    assert membership([4, 0.5, 0], geom, labels) is None
    geom["grid"]["origin"] = [10, 20, math.pi / 2]
    assert membership([9.5, 20.5, 0], geom, labels) == "A"


def test_replay_binding_and_future_geometry_rejection(tmp_path):
    g = populated(tmp_path)
    e = event("geometry", geometry())
    assert not g.ingest(e)
    e["payload"]["scope"] = "retrospective_final_map"
    with pytest.raises(ValueError):
        g.ingest(e)
    q = event("geometry", geometry(), 3)
    q["payload"]["source_cutoff_ns"] = 4
    with pytest.raises(ValueError):
        g.ingest(q)
    q = event("geometry", geometry(), 3)
    q["binding"]["map_epoch"] = "new"
    with pytest.raises(ValueError):
        g.ingest(q)
    with pytest.raises(ValueError):
        SceneGraph(g.path, "retrospective")


def test_bad_observation_and_write_failure_roll_back(tmp_path, monkeypatch):
    g = populated(tmp_path)
    before = copy.deepcopy(g.state)
    q = dict(
        objects=[dict(id=1, position=[99, 0, 0], geometry_revision=1)], viewpoints=[]
    )
    with pytest.raises(ValueError):
        g.ingest(event("observation", q, 3))

    def fail(*a):
        raise OSError("injected write failure")

    monkeypatch.setattr("rob7_scene_graph.engine.atomic", fail)
    with pytest.raises(OSError):
        g.ingest(event("geometry", geometry(), 3))
    assert g.state == before
