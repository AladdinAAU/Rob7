"""OEM visuals must not alter robot dynamics or joint topology."""
import xml.etree.ElementTree as ET

import pytest

from x30_sim.robot_description import replace_visuals


def test_visual_override_preserves_physics(tmp_path):
    mesh = tmp_path / 'body.stl'
    mesh.touch()
    root = ET.fromstring('<robot><link name="TORSO"><inertial><mass value="30.7"/></inertial>'
                         '<collision><geometry><box size="1 2 3"/></geometry></collision>'
                         '<visual><geometry><sphere radius="1"/></geometry></visual></link>'
                         '<joint name="knee" type="revolute"><axis xyz="0 1 0"/></joint></robot>')
    before = [ET.tostring(root.find(path)) for path in ('link/inertial', 'link/collision', 'joint')]
    override = tmp_path / 'visuals.urdf'
    override.write_text(f'<robot><link name="TORSO"><visual><geometry><mesh filename="file://{mesh.as_posix()}"/></geometry></visual></link></robot>')
    assert replace_visuals(root, override) == 1
    assert [ET.tostring(root.find(path)) for path in ('link/inertial', 'link/collision', 'joint')] == before
    assert root.find('link/visual/geometry/mesh') is not None


def test_invalid_override_does_not_partially_apply(tmp_path):
    root = ET.fromstring('<robot><link name="TORSO"><visual/></link></robot>')
    before = ET.tostring(root)
    override = tmp_path / 'bad.urdf'
    override.write_text('<robot><link name="missing"><visual/></link></robot>')
    with pytest.raises(ValueError, match='unknown link'):
        replace_visuals(root, override)
    assert ET.tostring(root) == before
