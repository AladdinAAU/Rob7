"""Standalone launch; explicit parameter file required, never included by navigation."""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.actions import OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('params_file', default_value='',description='Optional ROS YAML parameters'),
        DeclareLaunchArgument('config_file', default_value='',description='Canonical semantic_memory.json'),
        OpaqueFunction(function=_node)])


def _node(context):
    import json
    import os
    from pathlib import Path
    config=LaunchConfiguration('config_file').perform(context)
    yaml=LaunchConfiguration('params_file').perform(context)
    if bool(config)==bool(yaml):
        raise ValueError('provide exactly one config_file or params_file')
    if config:
        cfg=json.loads(Path(config).read_text())
        params={**cfg['binding'],**cfg['robot']}
        params['spool_dir']=os.path.expanduser(os.path.expandvars(params['spool_dir']))
        params['use_sim_time']=cfg['binding']['clock_domain']=='ros_sim'
        parameters=[params]
    else:
        parameters=[yaml]
    return [Node(package='x30_observation_client',executable='observation_client',parameters=parameters,output='screen')]
