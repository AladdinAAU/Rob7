"""Test bench only (not for the robot): hospital sim + Nav2 + Qwen person following + a web page to steer the person.

  QWEN_API_KEY=<key> ros2 launch rob7_person_follow_sim playground.launch.py base_url:=https://<host>/v1
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration as LC
from launch_ros.actions import Node

ROOT = os.environ.get('ROB7_ROOT', '/rob7')
SPAWN = ('0.42', '9.5', '1.5708')   # the robot starts in the hospital lobby facing north, the person 3 m ahead of it


def include(pkg, name, **args):
    return IncludeLaunchDescription(PythonLaunchDescriptionSource(os.path.join(get_package_share_directory(pkg), 'launch', name)),
                                    launch_arguments={k: str(v) for k, v in args.items()}.items())


def generate_launch_description():
    sim = {'use_sim_time': True}
    return LaunchDescription([
        DeclareLaunchArgument('base_url', default_value=os.environ.get('QWEN_BASE_URL', 'http://host.docker.internal:8010/v1')),
        DeclareLaunchArgument('refs_dir', default_value=ROOT + '/src/rob7_person_follow/refs/FemaleVisitor'),
        DeclareLaunchArgument('person_model', default_value='person_10', description='the Gazebo model the web page moves'),
        include('x30_sim', 'sim.launch.py', world='aws_hospital', locomotion='kinematic', gui='false', render='sw', thermal='false',
                depth='false', spawn_x=SPAWN[0], spawn_y=SPAWN[1], spawn_yaw=SPAWN[2]),
        include('x30_navigation', 'navigation.launch.py', mode='navigation', world='aws_hospital', localization='sim_odom',
                map=ROOT + '/src/x30_worlds/worlds/aws_hospital/map.yaml', map_to_odom_x=SPAWN[0], map_to_odom_y=SPAWN[1],
                map_to_odom_yaw=SPAWN[2]),
        Node(package='x30_task_executor', executable='executor', output='screen', parameters=[sim]),
        Node(package='rob7_person_follow_sim', executable='person_mover', output='screen',
             parameters=[sim, {'model': LC('person_model'), 'x': 0.4, 'y': 12.5, 'yaw': 1.5708}]),  # sim time: the person walks at the robot's clock
        Node(package='rob7_person_follow_sim', executable='playground', output='screen', parameters=[sim]),
        TimerAction(period=25.0, actions=[Node(package='rob7_person_follow', executable='person_follow', output='screen',
                                               parameters=[sim, {'refs_dir': LC('refs_dir'), 'base_url': LC('base_url')}])]),
    ])
