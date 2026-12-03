"""Start room segmentation, graph integration and the optional local viewer."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    params = LaunchConfiguration("params_file")
    clock = {
        "use_sim_time": ParameterValue(
            LaunchConfiguration("use_sim_time"), value_type=bool
        )
    }
    memory = {"memory_root": LaunchConfiguration("memory_root")}
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "params_file",
                description="Absolute path to a copy of config/new_world.yaml",
            ),
            DeclareLaunchArgument(
                "memory_root",
                description="This world's object-memory directory containing CURRENT.json",
            ),
            DeclareLaunchArgument("use_sim_time", default_value="true"),
            DeclareLaunchArgument("with_viewer", default_value="true"),
            DeclareLaunchArgument("with_navigator", default_value="false"),
            Node(package="rob7_scene_graph",executable="scene_graph_navigator",name="scene_graph_navigator",
                 parameters=[params,clock,memory],condition=IfCondition(LaunchConfiguration("with_navigator")),output="screen"),
            Node(
                package="rob7_room_segmentation",
                executable="room_segmentation",
                name="room_segmentation",
                parameters=[params, clock],
                output="screen",
            ),
            Node(
                package="rob7_scene_graph",
                executable="scene_graph",
                name="scene_graph",
                parameters=[params, clock, memory],
                output="screen",
            ),
            Node(
                package="rob7_scene_graph_viewer",
                executable="scene_graph_viewer",
                name="scene_graph_viewer",
                parameters=[params, clock, memory],
                condition=IfCondition(LaunchConfiguration("with_viewer")),
                output="screen",
            ),
        ]
    )
