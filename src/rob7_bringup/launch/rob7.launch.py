"""The whole system from one file.

  ros2 launch rob7_bringup rob7.launch.py target:=sim   ai:=qwen         # simulator + Nav2 + voice/text tasks
  ros2 launch rob7_bringup rob7.launch.py target:=sim   ai:=scene_graph memory_root:=/path/to/memory
  ros2 launch rob7_bringup rob7.launch.py target:=robot ai:=qwen         # real X30: goals go to move_base through the ROS 1 bridge

target  sim | robot       what executes goals: Gazebo + Nav2 (sim) or the robot's own move_base (robot)
ai      qwen | scene_graph | none
          qwen         voice/text -> Qwen JSON tasks -> goals on /robot/goals (named places in configs/qwen/map_*.json)
          scene_graph  camera+LiDAR observations -> object memory (offboard) -> rooms/objects graph -> live viewer
The recorded-data workbench is not part of this launch: python -m rob7_scene_graph.workbench --help
"""
import os
from pathlib import Path

from ament_index_python.packages import get_package_share_directory as share
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node

ROOT = Path(os.environ.get('ROB7_ROOT', '/rob7'))
ARGS = {  # name: (default, help)
    'target': ('sim', 'sim | robot'),
    'ai': ('qwen', 'qwen | scene_graph | none'),
    'world': ('default_arena', 'sim: world id (configs/sim/worlds.yaml) or default_arena'),
    'locomotion': ('kinematic', 'sim: kinematic | legged'),
    'gui': ('false', 'sim: Gazebo window'),
    'joystick': ('false', 'sim: on-screen joystick'),
    'depth': ('true', 'sim: depth image'),
    'thermal': ('true', 'sim: thermal camera'),
    'registry': ('', 'sim: worlds.yaml listing the world id (default configs/sim/worlds.yaml)'),
    'render': ('sw', 'sim: sw | gpu'),
    'nav': ('navigation', 'sim: navigation (saved map) | mapping | none'),
    'mapper': ('fastlio', 'sim mapping: fastlio | slam_toolbox | sim_odom'),
    'localization': ('fastlio', 'sim navigation: fastlio | amcl | sim_odom'),
    'places_file': ('', 'qwen: places the model may use (default configs/qwen/map_sim.json or map_lab.json)'),
    'rules_file': (str(ROOT / 'configs/qwen/rules.txt'), 'qwen: system prompt template'),
    'map_yaml': ('', 'qwen: map yaml when places are image pixels (lab map); empty = metres'),
    'base_url': (os.environ.get('QWEN_BASE_URL', ''), 'qwen: OpenAI-compatible endpoint, e.g. http://host:8010/v1'),
    'model': (os.environ.get('QWEN_MODEL', 'qwen3-vl'), 'qwen: model name'),
    'speech': ('false', 'qwen: microphone + wake word'),
    'tts': ('false', 'qwen: spoken replies'),
    'memory_root': ('', 'scene_graph: object-memory directory containing CURRENT.json'),
    'graph_params': (str(ROOT / 'configs/scene_graph/world.yaml'), 'scene_graph: parameters of graph, rooms and viewer'),
    'sysnav': ('false', 'scene_graph: also run the SysNav input bridge (profile sim.yaml / real.yaml by target)'),
    'explore': ('false', 'scene_graph: false | frontier (nearest-frontier on the Nav2 map) | true (TARE: needs sysnav:=true and scripts/fetch_exploration.sh)'),
    'observation_config': (str(ROOT / 'configs/semantic_memory.json'), 'scene_graph: observation client configuration'),
}


# TARE was too timid with matterport.yaml (values in brackets): smaller safety margins around viewpoints and graph edges, and
# more points needed before a spot counts as blocked. Nav2 still keeps the robot off real obstacles.
BOLD_TARE = {
    'kAutoStart': False,                          # explore_relay starts it when the robot reports /x30/ready
    'kViewPointCollisionMargin': 0.01,            # [0.1]
    'kViewPointCollisionMarginZPlus': 0.05,       # [0.25]
    'kViewPointCollisionMarginZMinus': 0.05,      # [0.25]
    'kKeyposeGraphCollisionCheckRadius': 0.03,    # [0.15]
    'kKeyposeGraphCollisionCheckPointNumThr': 6,  # [1] points needed before a spot counts as blocked
    'keypose_graph/kAddEdgeCollisionCheckRadius': 0.05,  # [0.2]
    'kTerrainCollisionThreshold': 0.45,           # [0.3] obstacle height in metres: a higher value means bolder
}


def include(package, launch_file, **arguments):
    path = os.path.join(share(package), 'launch', launch_file)
    return IncludeLaunchDescription(PythonLaunchDescriptionSource(path), launch_arguments=arguments.items())


def setup(context):
    a = {name: context.launch_configurations[name] for name in ARGS}
    if a['target'] not in ('sim', 'robot') or a['ai'] not in ('qwen', 'scene_graph', 'none'):
        raise ValueError('target must be sim|robot and ai must be qwen|scene_graph|none')
    sim = a['target'] == 'sim'
    clock = {'use_sim_time': sim}
    actions = []

    if sim:
        actions.append(include('x30_sim', 'sim.launch.py', world=a['world'], locomotion=a['locomotion'], gui=a['gui'],
                               joystick=a['joystick'], render=a['render'], registry=a['registry'], depth=a['depth'], thermal=a['thermal']))
        if a['nav'] != 'none':
            actions.append(include('x30_navigation', 'navigation.launch.py', mode=a['nav'], world=a['world'],
                                   mapper=a['mapper'], localization=a['localization']))

    if a['ai'] == 'qwen':
        places = a['places_file'] or str(ROOT / 'configs/qwen' / ('map_sim.json' if sim else 'map_lab.json'))
        actions += [
            Node(package='robot_task_handler', executable='handler', output='screen', parameters=[clock]),
            Node(package='qwen_voice_manager', executable='voice_manager', output='screen', parameters=[{
                **clock, 'map_file': places, 'rules_file': a['rules_file'], 'base_url': a['base_url'], 'model': a['model'],
                'speech_enabled': a['speech'] == 'true', 'tts_enabled': a['tts'] == 'true'}]),
        ]
        if sim:
            actions.append(Node(package='x30_task_executor', executable='executor', output='screen',
                                parameters=[{**clock, 'map_file': places, 'map_yaml': a['map_yaml']}]))
        else:
            actions += [Node(package='reach_module', executable='reach_publisher', output='screen'),
                        Node(package='teach_module', executable='teach', output='screen', parameters=[{'map_file': places}])]

    if a['ai'] == 'scene_graph':
        if not a['memory_root']:
            raise ValueError('ai:=scene_graph needs memory_root:=<object-memory directory with CURRENT.json>')
        actions += [
            include('x30_observation_client', 'observation.launch.py', config_file=a['observation_config'],
                    params_file=''),  # the Nav2 launch leaks its own params_file into every later include
            *([include('rob7_sysnav_bridge', 'inputs.launch.py', use_sim_time=str(sim).lower(),
                       params_file=os.path.join(share('rob7_sysnav_bridge'), 'config', a['target'] + '.yaml'))]
              if a['sysnav'] == 'true' else []),
            include('rob7_scene_graph', 'brain.launch.py', params_file=a['graph_params'], memory_root=a['memory_root'],
                    use_sim_time=str(sim).lower()),
        ]
        if a['explore'] not in ('false', 'true', 'frontier'):
            raise ValueError('explore must be false | true (TARE) | frontier')
        if a['explore'] in ('true', 'frontier'):
            # something must execute /robot/goals; the voice pipeline starts these only for ai:=qwen
            actions += ([Node(package='x30_task_executor', executable='executor', output='screen',
                              parameters=[{**clock, 'map_file': '', 'map_yaml': ''}])] if sim else
                        [Node(package='reach_module', executable='reach_publisher', output='screen')])
        if a['explore'] == 'frontier':
            actions.append(Node(package='rob7_bringup', executable='frontier_explorer', output='screen', parameters=[clock]))
        if a['explore'] == 'true':
            if a['sysnav'] != 'true':
                raise ValueError('explore:=true needs sysnav:=true (the bridge supplies registered_scan and state_estimation)')
            feeds = [('/registered_scan', '/sysnav_inputs/registered_scan'),
                     ('/state_estimation', '/sysnav_inputs/state_estimation'),
                     ('/state_estimation_at_scan', '/sysnav_inputs/state_estimation')]
            terrain = {**clock, 'vehicleHeight': 0.51}  # X30 standing height 0.504 m (hm3d world_selection.json)
            actions += [
                Node(package='terrain_analysis', executable='terrainAnalysis', output='screen', remappings=feeds, parameters=[terrain]),
                Node(package='terrain_analysis_ext', executable='terrainAnalysisExt', output='screen', remappings=feeds, parameters=[terrain]),
                # TARE exits when it starts before the simulator clock runs (start time zero), so retry until it holds.
                # matterport.yaml is tuned for fine-scale indoor scans; indoor.yaml declared HM3D explored at once.
                Node(package='tare_planner', executable='tare_planner_node', name='tare_planner_node', output='screen', remappings=feeds,
                     parameters=[os.path.join(share('tare_planner'), 'matterport.yaml'), {**clock, **BOLD_TARE}], respawn=True, respawn_delay=5.0),
                Node(package='rob7_bringup', executable='explore_relay', output='screen', parameters=[clock]),
            ]
    return actions


def generate_launch_description():
    return LaunchDescription([DeclareLaunchArgument(n, default_value=d, description=h) for n, (d, h) in ARGS.items()]
                             + [OpaqueFunction(function=setup)])
