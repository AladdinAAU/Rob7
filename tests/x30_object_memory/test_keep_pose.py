import math

from x30_observation_client.node import keep_pose


def pose(x=0., y=0., yaw_deg=0.):
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    return [c, -s, 0, x, s, c, 0, y, 0, 0, 1, 0, 0, 0, 0, 1]


ARGS = (0.4, 25.0, 30.0)


def test_first_frame_is_kept():
    assert keep_pose(None, pose(), 0, *ARGS)


def test_standing_still_is_redundant():
    assert not keep_pose((pose(), 0), pose(0.05, 0.0, 3.0), 5_000_000_000, *ARGS)


def test_moving_or_turning_enough_is_kept():
    assert keep_pose((pose(), 0), pose(0.5), 1_000_000_000, *ARGS)
    assert keep_pose((pose(), 0), pose(0, 0, 30), 1_000_000_000, *ARGS)


def test_waiting_long_enough_keeps_a_frame_anyway():
    assert keep_pose((pose(), 0), pose(), 31_000_000_000, *ARGS)
