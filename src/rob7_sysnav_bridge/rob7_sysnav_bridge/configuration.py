"""Startup-only configuration shared by the ROS node and CPU checks."""
import math

DEFAULTS = dict(
    input_mode='nav2_voxel_grid', voxel_topic='/local_costmap/voxel_grid',
    input_occupied_topic='/mapping/occupied_cloud', input_free_topic='/mapping/freespace_cloud',
    lidar_topic='/lidar_points', odom_topic='/odom', target_frame='map', base_frame='base_link',
    expected_voxel_frame='', expected_lidar_frame='',
    occupied_topic='/sysnav_inputs/occupied_cloud', free_topic='/sysnav_inputs/freespace_cloud',
    registered_scan_topic='/sysnav_inputs/registered_scan',
    state_estimation_topic='/sysnav_inputs/state_estimation',
    diagnostics_topic='/sysnav_inputs/diagnostics',
    input_reliability='best_effort', voxel_durability='volatile',
    tf_wait_s=1.0, tf_cache_s=10.0, max_message_age_s=2.0, future_tolerance_s=0.1,
    max_pair_skew_s=0.1, queue_size=3, max_voxels=2_000_000,
    max_output_points=500_000, max_lidar_points=2_000_000)


def validate(values):
    if set(values) - set(DEFAULTS):
        raise ValueError('unknown adapter parameters: ' + ', '.join(sorted(set(values) - set(DEFAULTS))))
    cfg = dict(DEFAULTS, **values)
    for name, default in DEFAULTS.items():
        value = cfg[name]
        if type(default) is float:
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(name + ' must be a positive finite number')
            cfg[name] = float(value)
        elif type(value) is not type(default):
            raise ValueError(name + ' has the wrong type')
    if cfg['input_mode'] not in ('nav2_voxel_grid', 'cloud_pair'):
        raise ValueError('input_mode must be nav2_voxel_grid or cloud_pair')
    if cfg['input_reliability'] not in ('best_effort', 'reliable'):
        raise ValueError('input_reliability must be best_effort or reliable')
    if cfg['voxel_durability'] not in ('volatile', 'transient_local'):
        raise ValueError('voxel_durability must be volatile or transient_local')
    for key in ('queue_size', 'max_voxels', 'max_output_points', 'max_lidar_points'):
        if cfg[key] <= 0:
            raise ValueError(key + ' must be positive')
    if cfg['tf_cache_s'] < cfg['max_message_age_s'] + cfg['tf_wait_s']:
        raise ValueError('tf_cache_s must cover max_message_age_s + tf_wait_s')
    if cfg['target_frame'] == cfg['base_frame']:
        raise ValueError('target_frame and base_frame must differ')
    for key in ('target_frame', 'base_frame', 'expected_voxel_frame', 'expected_lidar_frame'):
        name = cfg[key]
        if ((not name and key in ('target_frame', 'base_frame')) or name.startswith('/')
                or any(x.isspace() for x in name)):
            raise ValueError(key + ' must be a TF frame name without a leading slash/spaces')
    required = ['occupied_topic', 'free_topic', 'registered_scan_topic', 'state_estimation_topic', 'diagnostics_topic']
    required += ['voxel_topic'] if cfg['input_mode'] == 'nav2_voxel_grid' else ['input_occupied_topic', 'input_free_topic']
    for key in required:
        if not cfg[key] or any(x.isspace() for x in cfg[key]):
            raise ValueError(key + ' must be a nonempty ROS topic name')
    outputs = [cfg[k] for k in ['occupied_topic', 'free_topic', 'registered_scan_topic', 'state_estimation_topic', 'diagnostics_topic']]
    inputs = [cfg['voxel_topic']] if cfg['input_mode'] == 'nav2_voxel_grid' else [cfg['input_occupied_topic'], cfg['input_free_topic']]
    inputs += [cfg[k] for k in ['lidar_topic', 'odom_topic'] if cfg[k]]
    if len(set(outputs)) != len(outputs) or len(set(inputs)) != len(inputs) or set(inputs) & set(outputs):
        raise ValueError('input/output topic collision')
    return cfg


def load_profile(path):
    from pathlib import Path
    import yaml
    document = yaml.safe_load(Path(path).read_text(encoding='utf-8'))
    if not isinstance(document, dict) or set(document) != {'sysnav_input_bridge'}:
        raise ValueError('profile root must be exactly sysnav_input_bridge')
    block = document['sysnav_input_bridge']
    if not isinstance(block, dict) or set(block) != {'ros__parameters'} or not isinstance(block['ros__parameters'], dict):
        raise ValueError('profile needs a ros__parameters dictionary')
    params = dict(block['ros__parameters'])
    clock = params.pop('use_sim_time', None)
    if type(clock) is not bool:
        raise ValueError('profile must explicitly set use_sim_time: true or false')
    return dict(validate(params), use_sim_time=clock)


def main():
    import argparse
    import json
    parser = argparse.ArgumentParser(description='Validate a SysNav adapter profile without subscribing or publishing')
    parser.add_argument('params_file')
    args = parser.parse_args()
    params = load_profile(args.params_file)
    print(json.dumps(dict(status='configuration_valid', live_sensors_or_TF_checked=False, parameters=params), indent=2))
