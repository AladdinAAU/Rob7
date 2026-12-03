import importlib.util
from pathlib import Path

import numpy as np

# loaded by path: this test folder is itself named rob7_bringup
_spec = importlib.util.spec_from_file_location(
    'frontier_explorer', Path(__file__).resolve().parents[2] / 'src/rob7_bringup/rob7_bringup/frontier_explorer.py')
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)
pick_frontier, still_unknown = _module.pick_frontier, _module.still_unknown


def room():
    g = np.full((40, 40), -1, np.int16)
    g[5:35, 5:35] = 0            # free square, unknown outside
    g[4, 4:36] = g[35, 4:36] = g[4:36, 4] = g[4:36, 35] = 100
    g[4, 18:22] = -1             # a doorway: the only opening to unknown space
    return g


def test_goes_through_the_opening_and_nothing_else():
    spot = pick_frontier(room(), 0.1, (0.0, 0.0), (1.0, 1.0), [], min_cells=1, clearance_m=0.0, min_dist=0.0)
    assert spot is not None and abs(spot[0] - 2.0) < 0.5 and spot[1] < 0.8


def test_blacklisted_opening_ends_exploration():
    assert pick_frontier(room(), 0.1, (0.0, 0.0), (1.0, 1.0), [(2.0, 0.55)], min_cells=1, clearance_m=0.0, min_dist=0.0) is None


def test_gap_too_narrow_for_the_body_is_not_a_way_through():
    g = np.full((40, 80), -1, np.int16)
    g[5:35, 5:75] = 0
    g[4, 4:76] = g[35, 4:76] = g[4:36, 4] = g[4:36, 75] = 100
    g[5:35, 40] = 100
    g[20, 40] = 0                # one-cell slit in the dividing wall
    g[4, 55:65] = -1             # the only opening to unknown space is behind the slit
    args = (g, 0.1, (0.0, 0.0), (1.0, 2.0), [])
    assert pick_frontier(*args, min_cells=1, clearance_m=0.0, min_dist=0.0) is not None
    assert pick_frontier(*args, min_cells=1, clearance_m=0.0, min_dist=0.0, passage_m=0.3) is None


def test_mapped_goal_is_no_longer_worth_driving_to():
    g = room()
    assert still_unknown(g, 0.1, (0.0, 0.0), (2.0, 0.55))
    assert not still_unknown(g, 0.1, (0.0, 0.0), (2.0, 2.0))


def test_closed_room_is_complete():
    g = room(); g[4, 18:22] = 100
    assert pick_frontier(g, 0.1, (0.0, 0.0), (1.0, 1.0), [], min_cells=1, clearance_m=0.0, min_dist=0.0) is None
