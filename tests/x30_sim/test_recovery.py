import math
from types import SimpleNamespace as N

import pytest

from x30_sim.recovery import pose_values, recovery_target, upright


def pose(roll=0., yaw=0.):
    return N(position=N(x=1., y=2., z=.51), orientation=N(
        x=math.sin(roll/2)*math.cos(yaw/2), y=math.sin(roll/2)*math.sin(yaw/2),
        z=math.cos(roll/2)*math.sin(yaw/2), w=math.cos(roll/2)*math.cos(yaw/2)))


def test_only_upright_standing_poses_are_checkpoints():
    assert upright(pose_values(pose()), .51)
    assert not upright(pose_values(pose(roll=.8)), .51)
    assert not upright(pose_values(pose()), 1.2)


def test_retreat_uses_older_checkpoint_and_preserves_heading():
    old = pose_values(pose(yaw=.6))
    recent = dict(old, x=9.)
    assert recovery_target([(5., old), (9.9, recent)], 10., {}) == old
    assert recovery_target([(9.9, recent)], 10., old) == old
    assert old['yaw'] == pytest.approx(.6)


def test_nonfinite_or_invalid_pose_cannot_be_used_for_recovery():
    p = pose()
    p.position.x = float('nan')
    with pytest.raises(ValueError):
        pose_values(p)
    p = pose()
    p.orientation.w = 0.
    with pytest.raises(ValueError):
        pose_values(p)
