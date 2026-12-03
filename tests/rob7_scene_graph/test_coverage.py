import copy

import pytest
from rob7_scene_graph.coverage import validate
from test_engine import event, populated


def test_retained_view_gains_real_coverage_and_graph_summarizes_voxels(tmp_path):
    graph = populated(tmp_path)
    view = {k: v for k, v in graph.state["viewpoints"]["v"].items() if k != "region_id"}
    view["visible_voxels"] = dict(
        frame="map",
        scope="camera_visible_surface_returns",
        voxel_size_m=1.0,
        origin_map_xyz=[0.0, 0.0, 0.0],
        distance_m=5.0,
        indices=[[0, 0, 0], [2, 0, 0]],
    )
    graph.ingest(event("observation", dict(objects=[], viewpoints=[view]), 3))
    assert graph.state["coverage_summary"]["visible_surface_voxels"] == 2
    assert graph.state["coverage_summary"]["viewpoints_with_voxels"] == 1
    assert graph.state["regions"]["A"]["representative_viewpoint_id"] == "v"
    bad = copy.deepcopy(view)
    bad["id"] = "bad"
    bad["visible_voxels"]["voxel_size_m"] = 0.5
    with pytest.raises(ValueError):
        graph.ingest(event("observation", dict(objects=[], viewpoints=[bad]), 4))


def test_duplicate_voxels_do_not_inflate_coverage():
    with pytest.raises(ValueError):
        validate(
            dict(
                frame="map",
                scope="camera_visible_surface_returns",
                voxel_size_m=0.2,
                origin_map_xyz=[0.0, 0.0, 0.0],
                indices=[[1, 2, 3], [1, 2, 3]],
            )
        )
