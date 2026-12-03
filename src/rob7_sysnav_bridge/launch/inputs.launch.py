from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare
from rob7_sysnav_bridge.configuration import load_profile


def launch_node(context):
    params = load_profile(LaunchConfiguration('params_file').perform(context))
    override = LaunchConfiguration('use_sim_time').perform(context).lower()
    if override:
        if override not in ('true', 'false'):
            raise ValueError('use_sim_time override must be true or false')
        params['use_sim_time'] = override == 'true'
    return [Node(package='rob7_sysnav_bridge', executable='sysnav_input_bridge',
                 name='sysnav_input_bridge', output='screen', parameters=[params])]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('params_file', default_value=PathJoinSubstitution([
            FindPackageShare('rob7_sysnav_bridge'), 'config', 'sim.yaml']),
            description='Absolute path to an edited adapter YAML profile'),
        DeclareLaunchArgument('use_sim_time', default_value='',
            description='Empty uses the YAML setting; true for simulation/bag clock, false for real sensor clocks'),
        OpaqueFunction(function=launch_node),
    ])
