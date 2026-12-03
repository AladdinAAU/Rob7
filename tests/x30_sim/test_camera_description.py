"""Check the actual expanded URDF, including the launch-time depth override."""
import copy
from pathlib import Path
import xml.etree.ElementTree as ET

import pytest

from x30_sim import config, robot_description, bridge_config


@pytest.mark.parametrize('depth', [False, True])
@pytest.mark.parametrize('camera', [False, True])
def test_depth_override_reaches_expanded_robot(depth, camera):
    pytest.importorskip('xacro')
    ament = pytest.importorskip('ament_index_python.packages')
    ament.get_package_share_directory('x30_description')
    original = config.find_robot_config()
    cfg = copy.deepcopy(config.load_robot_config(original))
    cfg['camera']['depth'] = depth
    cfg['camera']['enabled'] = camera
    xacro = Path(__file__).resolve().parents[2] / 'src' / 'x30_sim' / 'urdf' / 'x30_sim.urdf.xacro'
    text, _ = robot_description.build(xacro, original, 'kinematic', False, cfg)
    root = ET.fromstring(text)
    types = [sensor.get('type') for sensor in root.iter('sensor')]
    assert types.count('rgbd_camera') == int(depth and camera)
    assert types.count('camera') == int(not depth and camera)
    assert types.count('gpu_lidar') == 4
    topics = {entry['ros_topic_name'] for entry in bridge_config.bridge_entries(cfg, 'kinematic', False)}
    assert (cfg['topics']['rgb'] in topics) == camera
    assert (cfg['topics']['depth'] in topics) == (depth and camera)
