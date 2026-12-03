"""Fresh epoch for a hospital AI 2 run: config.json (memory + observation client) and world.yaml (graph), same binding."""
import datetime
import json
import os
import pathlib
import re

root = pathlib.Path(__file__).resolve().parents[1]
live = root / '.hospital_live'
url = os.environ['QWEN_BASE_URL']
world = os.environ.get('WORLD', 'aws_hospital')  # any id from configs/sim/worlds.yaml
epoch = ('hospital' if world == 'aws_hospital' else world) + '_' + datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')

cfg = json.loads((root / '.hm3d_live/config.json').read_text())  # tuned live settings from the HM3D profile
cfg['binding'].update(robot_id='rob7_sim', map_id=world, map_epoch=epoch, clock_epoch=epoch + '_clock')
cfg['store_dir'] = '/memory/' + epoch  # one folder per run, so earlier runs are kept
cfg['qwen'].update(base_url=os.environ.get('MEMORY_QWEN_URL', url), revision='Qwen3VL-8B-Q8_0')  # the memory service only accepts https or loopback; the graph node takes any URL
(live / 'config.json').write_text(json.dumps(cfg, indent=2) + '\n')

params = (root / 'configs/scene_graph/world_hm3d.yaml').read_text()


def sub(pattern, replacement):
    global params
    params, n = re.subn(pattern, lambda m: replacement, params, count=1)
    assert n == 1, 'world_hm3d.yaml changed, no match for ' + pattern


sub(r'(?m)^    floor_z: .*$', '    floor_z: -0.5088  # odom origin is the standing base pose at spawn')
sub(r'max_map_cells: 500000', 'max_map_cells: 4000000')  # the mapper grid is 100 m at 0.05 m
sub(r'(?m)^    map_topic: /remap/map$', '    map_topic: /map')
sub(r'(?m)^    binding_json: .*$', "    binding_json: '" + json.dumps(cfg['binding']) + "'")
head, sep, tail = params.partition('    binding_json:')
tail, n = re.subn(r"(?m)^    output_dir: ''$", '    output_dir: /rob7/.hospital_live/graph_out/' + epoch, tail, count=1)
assert n == 1
params = head + sep + tail
if not os.environ.get('CAPTURE_ONLY'):  # CAPTURE_ONLY=1: Qwen stays off during capture, enrich later on the saved run
    sub(r'qwen_enabled: false', 'qwen_enabled: true')
    sub(r"qwen_base_url: ''", "qwen_base_url: '" + url + "'")
(live / 'world.yaml').write_text(params)
(live / 'graph_out').mkdir(exist_ok=True)
print(epoch)
