import numpy as np
import pytest
from conftest import observation, detector
from x30_semantic_map.semantic_map import SemanticMap
from x30_semantic_map.datatypes import Detection


def test_map_transform_ids_confirmation_and_restart(factory):
    memory = factory()
    for seq in range(4):

        def move(m, p):
            m["T_map_camera"]["matrix"][3] = 10
            m["T_map_camera"]["matrix"][7] = 20

        ack = memory.accept(observation(seq, mutate=move).wire)
        assert ack["revision"] == seq + 1
    row = memory.objects()["objects"][0]
    assert row["id"] == 1 and row["n_obs"] == 4
    assert row["status"] == "confirmed"
    assert np.allclose(row["position"], [10, 20, 2], atol=0.02)
    assert row["views"][0]["observation_id"] == "robot/session/0"
    evidence = row["views"][0]["evidence"]
    assert evidence["geometry_revision"] == 1 and evidence["object_id"] == 1
    assert evidence["acquisition_T_map_camera"]["matrix"][3] == 10
    assert evidence["inliers"] >= 5 and len(evidence["surface_spread_m"]) == 3
    restored = factory()
    assert restored.objects() == memory.objects()
    assert restored.accept(observation(3, mutate=move).wire)["status"] == "duplicate"
    assert restored.objects()["revision"] == 4


def test_unsupported_geometry_never_becomes_zero_position(factory):
    memory = factory()
    memory.accept(observation(points=False).wire)
    result = memory.objects()
    assert result["objects"] == []
    assert result["unsupported"][0]["position"] is None
    assert result["unsupported"][0]["reason"] == "too_few_points"


def test_expiry_after_detector_and_nonfinite_cloud_cannot_mutate(factory):
    now = [1_000_000_000]

    def slow(image):
        now[0] = 20_000_000_000
        return detector(image)

    memory = factory(clock=lambda: now[0], detect=slow)
    with pytest.raises(ValueError, match="expired"):
        memory.accept(observation().wire)
    assert memory.objects()["revision"] == 0
    now[0] = 5_000_000_000

    def nan_point(m, p):
        xyz = np.frombuffer(p[1], "<f4").copy()
        xyz[0] = np.nan
        p[1] = xyz.tobytes()

    with pytest.raises(ValueError, match="nonfinite"):
        memory.accept(observation(mutate=nan_point).wire)


@pytest.mark.parametrize(
    "change",
    [
        lambda m: m.update(map_epoch="other"),
        lambda m: m.update(localization_revision="other"),
        lambda m: m.update(clock_epoch="other"),
        lambda m: m.update(session_id="other"),
    ],
)
def test_epoch_or_session_change_rejected(factory, change):
    memory = factory()
    memory.accept(observation().wire)
    with pytest.raises(ValueError):
        memory.accept(observation(1, mutate=lambda m, p: change(m)).wire)
    assert memory.objects()["revision"] == 1


def test_covisible_nearby_similar_objects_are_not_merged():
    core = SemanticMap()

    def det(x, obs):
        return Detection(
            "chair", 0.9, np.array([x, 0.0, 2.0]), np.array([0.1, 0.1, 0.1]), 20, obs
        )

    for i in range(5):
        core.process([det(0, f"o{i}"), det(0.15, f"o{i}")], float(i + 1), np.zeros(3))
    assert len(core.objects) == 2
    assert all(o.n_obs == 5 for o in core.objects.values())
    assert all(core.status(o) == "confirmed" for o in core.objects.values())
    assert np.allclose(core.objects[1].position, [0, 0, 2])
    assert np.allclose(core.objects[2].position, [0.15, 0, 2])


def test_movement_outside_gate_preserves_uncertain_identity():
    core = SemanticMap()

    def det(x):
        return Detection(
            "chair", 0.9, np.array([x, 0.0, 2.0]), np.array([0.1, 0.1, 0.1]), 20, "o"
        )

    for i in range(4):
        core.process([det(0)], float(i + 1), np.zeros(3))
    core.process([det(2)], 5.0, np.zeros(3))
    assert core.status(core.objects[1]) == "historical"
    assert core.status(core.objects[2]) == "ambiguous"
    with pytest.raises(ValueError, match="time"):
        core.process([det(0)], 4.0, np.zeros(3))


def test_ambiguous_association_and_expired_results_are_explicit(factory):
    core = SemanticMap()

    def det(x):
        return Detection(
            "chair", 0.9, np.array([x, 0.0, 2.0]), np.array([0.1, 0.1, 0.1]), 20, "o"
        )

    core.process([det(0), det(0.2)], 1.0, np.zeros(3))
    core.process([det(0.1)], 2.0, np.zeros(3))
    assert all(o.ambiguous for o in core.objects.values())
    now = [5_000_000_000]
    memory = factory(clock=lambda: now[0])
    memory.accept(observation().wire)
    now[0] = 20_000_000_000
    result = memory.objects()
    assert (
        result["result_status"] == "stale"
        and result["objects"][0]["status"] == "historical"
    )


def test_stationary_geometry_is_identical_when_revision_is_unchanged(factory):
    import numpy as np
    from conftest import observation

    def side_mask(image):
        mask = np.zeros(image.shape[:2], bool)
        mask[30:70, 30:50] = True
        return [dict(label="bottle", score=0.95, mask=mask)]

    now = [1_000_000_000]
    memory = factory(clock=lambda: now[0], detect=side_mask)
    previous = None
    for i in range(16):
        now[0] = 1_000_000_000 + i * 500_000_000
        memory.accept(observation(i, stamp_ns=now[0]).wire)
        obj = memory.store.state["objects"][0]
        if previous and previous["geometry_revision"] == obj["geometry_revision"]:
            assert obj["position"] == previous["position"]
            assert obj["size"] == previous["size"]
        previous = obj


def test_small_object_crop_is_preserved_with_quality_warning(factory):
    import numpy as np
    from conftest import observation

    def detect(image):
        mask = np.zeros(image.shape[:2], bool)
        mask[30:70, 36:50] = True
        return [dict(label="bottle", score=0.95, mask=mask)]

    memory = factory(detect=detect)
    memory.accept(observation().wire)
    views = memory.store.state["objects"][0]["views"]
    assert views and views[0]["evidence"]["low_resolution"]
    assert views[0]["size_px"][0] == 14
