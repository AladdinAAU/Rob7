"""Run the follower on the robot:  QWEN_API_KEY=<key> ros2 launch rob7_person_follow follow.launch.py base_url:=https://<host>/v1"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration as LC
from launch_ros.actions import Node


def generate_launch_description():
    refs = os.path.join(get_package_share_directory('rob7_person_follow'), 'refs', 'FemaleVisitor')
    return LaunchDescription([
        DeclareLaunchArgument('base_url', default_value=os.environ.get('QWEN_BASE_URL', '')),
        DeclareLaunchArgument('refs_dir', default_value=refs),
        DeclareLaunchArgument('use_sim_time', default_value='false'),
        Node(package='rob7_person_follow', executable='person_follow', output='screen',
             parameters=[{'use_sim_time': LC('use_sim_time'), 'refs_dir': LC('refs_dir'), 'base_url': LC('base_url')}]),
    ])
