import numpy as np
from rob7_room_segmentation.geometry import Evidence, Settings, Tracker, segment
from rob7_room_segmentation.geometry import split_regions


def test_scan_votes_and_lru_limit():
    e = Evidence(0.1, 0.1, 2, 0, 2)
    e.integrate(np.array([[0.05, 0.05, 1.05]] * 10))
    assert list(e.cells.values()) == [1]
    e.integrate(np.array([[0.05, 0.05, 1.05]]))
    assert list(e.cells.values()) == [2]
    e.integrate(np.array([[0.25, 0.05, 1.05], [0.45, 0.05, 1.05]]))
    assert len(e.cells) == 2 and e.evictions == 1


def test_world_evidence_reprojects_after_map_origin_shift():
    e = Evidence(0.1, 0.1, 20, 0, 2)
    e.integrate(np.array([[0.15, 0.15, 1.05]]))
    a = e.raster((5, 5), 0.1, [0, 0], 0)
    b = e.raster((5, 5), 0.1, [0.1, 0], 0)
    assert a[3, 1, 10] == 1 and b[3, 0, 10] == 1


def test_two_regions_separated_through_narrow_opening():
    d = np.zeros((100, 130), bool)
    d[10:90, 5:60] = 1
    d[10:90, 70:125] = 1
    d[47:53, 60:70] = 1
    labels, _ = split_regions(d, 0.1, 0.45)
    assert labels.max() == 2 and np.all(labels[d] > 0) and not np.any(labels[~d])


def test_overlap_ids_survive_proposal_number_permutation():
    tracker = Tracker(confirm_updates=2)
    a = np.zeros((10, 10), np.int32)
    a[:, :4] = 1
    a[:, 6:] = 2
    first, _ = tracker.update(a)
    b = np.where(a == 1, 2, np.where(a == 2, 1, 0))
    second, status = tracker.update(b)
    assert np.array_equal(first, second) and set(status.values()) == {
        "repeated_proposal"
    }


def test_split_keeps_one_parent_id_and_creates_new_child():
    t = Tracker()
    a = np.ones((10, 10), np.int32)
    t.update(a)
    b = a.copy()
    b[:, 5:] = 2
    result, _ = t.update(b)
    assert set(np.unique(result)) == {1, 2}


def test_empty_wall_evidence_does_not_invent_walls():
    hits = np.zeros((50, 50, 14), np.uint16)
    observed = np.ones((50, 50), bool)
    occupied = np.zeros_like(observed)
    labels, walls = segment(hits, observed, occupied, 0.1, 0.8, 0.1, Settings())
    assert not labels.any() and not walls.any()


def test_ids_survive_map_growth_and_integer_origin_shift():
    tracker = Tracker(confirm_updates=2)
    original = np.array([[1, 1, 0], [0, 2, 2]], np.int32)
    first, _ = tracker.update(original, resolution=1.0, origin=[0.0, 0.0], yaw=0.0)
    # Grow left and below: identical physical rooms move right in the raster.
    expanded = np.zeros((4, 5), np.int32)
    expanded[:2, 1:4] = np.where(original == 1, 9, np.where(original == 2, 7, 0))
    result, status = tracker.update(
        expanded, resolution=1.0, origin=[-1.0, -2.0], yaw=0.0
    )
    assert np.array_equal(result[:2, 1:4], first)
    assert set(status.values()) == {"repeated_proposal"}


def test_rotated_map_growth_uses_map_coordinates():
    tracker = Tracker()
    labels = np.ones((2, 2), np.int32)
    first, _ = tracker.update(
        labels, resolution=0.5, origin=[10.0, 20.0], yaw=np.pi / 2
    )
    expanded = np.zeros((3, 3), np.int32)
    expanded[1:, 1:] = 5
    result, _ = tracker.update(
        expanded, resolution=0.5, origin=[10.0, 19.5], yaw=np.pi / 2
    )
    assert np.array_equal(result[1:, 1:], first)


def test_non_aligned_grid_allocates_fresh_ids_without_reusing_old_ones():
    tracker = Tracker()
    labels = np.ones((3, 3), np.int32)
    tracker.update(labels, resolution=1.0, origin=[0.0, 0.0], yaw=0.0)
    moved, _ = tracker.update(labels, resolution=1.0, origin=[0.4, 0.0], yaw=0.0)
    assert set(np.unique(moved)) == {2}
    changed, _ = tracker.update(labels, resolution=0.5, origin=[0.4, 0.0], yaw=0.0)
    assert set(np.unique(changed)) == {3}


def test_room_missing_for_a_few_updates_keeps_its_id_then_expires():
    tracker = Tracker(ghost_updates=2)
    both = np.zeros((6, 12), np.int32)
    both[:, :5] = 1
    both[:, 7:] = 2
    first, _ = tracker.update(both)
    only_two = np.where(both == 2, 1, 0).astype(np.int32)  # proposal numbers are arbitrary
    tracker.update(only_two)
    back, _ = tracker.update(both)
    assert np.array_equal(back, first)  # the room that blinked out is not re-numbered
    for _ in range(3):
        gone, _ = tracker.update(only_two)
    returned, _ = tracker.update(both)
    assert returned[0, 0] not in (first[0, 0],)  # expired after ghost_updates, a fresh ID
    old_behaviour = Tracker(ghost_updates=0)
    old_behaviour.update(both)
    old_behaviour.update(only_two)
    assert old_behaviour.update(both)[0][0, 0] != first[0, 0]
