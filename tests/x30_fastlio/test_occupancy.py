import numpy as np
import pytest

from x30_fastlio.occupancy import OccupancyGrid2D


def test_snapshot_restores_exact_cells_and_rejects_shifted_frame(tmp_path):
    grid = OccupancyGrid2D(.1, 10.)
    square_room(grid, (0., 0., 0.))
    path = tmp_path / 'grid.npz'
    np.savez(path, log_odds=grid.log_odds, touched=grid.touched,
             resolution=grid.res, origin=grid.origin)
    restored = OccupancyGrid2D(.1, 10.)
    restored.load_snapshot(path)
    np.testing.assert_array_equal(restored.log_odds, grid.log_odds)
    np.testing.assert_array_equal(restored.touched, grid.touched)
    np.savez(path, log_odds=grid.log_odds, touched=grid.touched,
             resolution=grid.res, origin=grid.origin+.1)
    with pytest.raises(ValueError, match='geometry'):
        restored.load_snapshot(path)


def test_invalid_snapshot_leaves_grid_unchanged(tmp_path):
    grid = OccupancyGrid2D(.1, 10.)
    path = tmp_path / 'bad.npz'
    bad = grid.log_odds.copy()
    bad[0, 0] = np.nan
    np.savez(path, log_odds=bad, touched=grid.touched,
             resolution=grid.res, origin=grid.origin)
    with pytest.raises(ValueError, match='invalid'):
        grid.load_snapshot(path)
    assert not grid.touched.any()
    assert not grid.log_odds.any()


def square_room(grid, pose, half=3.0, rays=360):
    angles = np.linspace(-np.pi, np.pi, rays, endpoint=False)
    # distance to the walls of an axis-aligned square room centred on the origin
    ranges = []
    for a in angles:
        dx, dy = np.cos(a), np.sin(a)
        candidates = [(half - pose[0]) / dx if dx > 1e-9 else (-half - pose[0]) / dx if dx < -1e-9 else np.inf,
                      (half - pose[1]) / dy if dy > 1e-9 else (-half - pose[1]) / dy if dy < -1e-9 else np.inf]
        ranges.append(min(candidates))
    for _ in range(3):  # a few scans so the free space accumulates beyond the cell threshold
        grid.integrate(pose, angles - pose[2], ranges, 0.3, 20.0)


def test_room_walls_occupied_inside_free():
    grid = OccupancyGrid2D(0.1, 20.0)
    square_room(grid, (0.0, 0.0, 0.0))
    data, ox, oy, w, h = grid.to_message_data()
    image = data.reshape(h, w)

    def cell(x, y):
        return image[int((y - oy) / 0.1), int((x - ox) / 0.1)]
    assert cell(0.0, 0.0) == 0 and cell(1.5, -1.0) == 0
    assert cell(3.0, 0.0) == 100 and cell(0.0, -3.0) == 100
    assert cell(3.8, 3.8) == -1          # outside the room: never seen


def test_scan_pose_yaw_is_applied():
    grid = OccupancyGrid2D(0.1, 20.0)
    for _ in range(3):
        grid.integrate((0.0, 0.0, np.pi / 2), [0.0], [2.0], 0.3, 20.0)   # ray along +y
    data, ox, oy, w, h = grid.to_message_data()
    image = data.reshape(h, w)
    assert image[int((2.0 - oy) / 0.1), int((0.0 - ox) / 0.1)] == 100


def test_no_returns_and_nothing_seen():
    grid = OccupancyGrid2D(0.1, 20.0)
    assert grid.to_message_data() is None
    grid.integrate((0, 0, 0), [0.0], [float('inf')], 0.3, 20.0)
    assert grid.to_message_data() is None


def test_wall_return_beyond_old_twelve_metre_cutoff_is_mapped():
    grid = OccupancyGrid2D(.1, 40.0)
    grid.integrate((0, 0, 0), [0.0], [16.0], .6, 20.0)
    row, col = grid._index(16.0, 0.0)
    assert grid.touched[row, col]
    assert grid.log_odds[row, col] > .5
