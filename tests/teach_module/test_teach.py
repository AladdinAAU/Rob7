import json

import pytest
import rclpy
from nav_msgs.msg import Odometry
from rclpy.parameter import Parameter
from rob7_msgs.msg import CustomTeach
from teach_module.teach import Teach


@pytest.fixture
def node(tmp_path):
    path = tmp_path / 'map.json'
    path.write_text('[]')
    rclpy.init()
    n = Teach()
    n.set_parameters([Parameter('map_file', value=str(path))])
    yield n, path
    n.destroy_node()
    rclpy.shutdown()


def test_teach_then_remove(node):
    n, path = node
    odom = Odometry()
    odom.pose.pose.position.x, odom.pose.pose.position.y = 1.5, 2.5
    n.on_odom(odom)
    n.on_teach(CustomTeach(action=CustomTeach.TEACH, place_id='Desk', description='my desk'))
    assert json.loads(path.read_text()) == [dict(x=1.5, y=2.5, name='Desk', descriptor='my desk')]
    n.on_teach(CustomTeach(action=CustomTeach.REMOVE, place_id='Desk'))
    assert json.loads(path.read_text()) == []


def test_teach_without_odometry_leaves_file_unchanged(node):
    n, path = node
    n.on_teach(CustomTeach(action=CustomTeach.TEACH, place_id='Desk', description='d'))
    assert json.loads(path.read_text()) == []
