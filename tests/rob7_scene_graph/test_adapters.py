import json
from types import SimpleNamespace

import numpy as np
import pytest
from rob7_scene_graph.adapters import (
    RoomPair,
    decode_labels,
    geometry,
    read_snapshot,
)
from rob7_scene_graph.engine import canonical, sha


def report(stamp=10):
    return dict(
        schema_version=1,
        frame_id="map",
        stamp_ns=stamp,
        label_image=dict(
            shape=[1, 2],
            row_zero="top",
            resolution=1,
            origin_map_xy=[0, 0],
            origin_yaw=0,
        ),
        regions=[
            dict(
                id=1,
                area_m2=1,
                centroid_map_xy=[0.5, 0.5],
                polygons_map_xy=[],
                adjacent_proposal_ids=[],
            )
        ],
    )


def test_exact_pairing_and_bounded_unmatched_inputs():
    pair = RoomPair()
    assert pair.add("report", 10, report()) is None
    assert pair.add("image", 11, np.array([[1, 0]])) is None
    result = pair.add("image", 10, np.array([[1, 0]]))
    assert result["regions"][0]["id"] == "room:1"
    assert result["labels_rle"] == [[1, 1], [0, 1]]
    for stamp in range(20, 40):
        pair.add("report", stamp, report(stamp))
    assert len(pair.reports) == 4
    with pytest.raises(ValueError):
        geometry(report(), np.ones((3, 4)))


def test_padded_big_endian_image():
    msg = SimpleNamespace(
        encoding="32SC1",
        height=2,
        width=2,
        step=12,
        is_bigendian=True,
        data=np.array([1, 2, 99, 3, 4, 99], dtype=">i4").tobytes(),
    )
    assert decode_labels(msg).tolist() == [[1, 2], [3, 4]]
    msg.step = 7
    with pytest.raises(ValueError):
        decode_labels(msg)


def test_snapshot_integrity(tmp_path):
    raw = canonical(dict(schema=1, objects=[]))
    key = sha(raw)
    (tmp_path / "snapshots").mkdir()
    (tmp_path / "CURRENT.json").write_text(json.dumps(dict(current=key)))
    file = tmp_path / "snapshots" / (key + ".json")
    file.write_bytes(raw)
    assert read_snapshot(tmp_path)[0] == key
    file.write_bytes(raw + b" ")
    with pytest.raises(ValueError):
        read_snapshot(tmp_path)


