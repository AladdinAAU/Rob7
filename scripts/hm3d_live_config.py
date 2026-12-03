"""Create a fresh live epoch for an HM3D run: .hm3d_live/config.json (memory service + observation client) and
.hm3d_live/world_hm3d.yaml (scene-graph params with the same binding). Usage: python scripts/hm3d_live_config.py <recorded run dir>"""
import datetime
import json
import os
import pathlib
import re
import sys

root = pathlib.Path(__file__).resolve().parents[1]
run = pathlib.Path(sys.argv[1])
cfg = json.loads((run / 'config.json').read_text())
scene = os.environ.get('HM3D_SCENE', '00805')
epoch = 'hm3d_' + scene + '_live_' + datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
if scene != '00805': cfg['binding']['map_id'] = 'hm3d_' + scene
cfg['binding'].update(map_epoch=epoch, clock_epoch=epoch + '_clock')
live = root / '.hm3d_live'
(live).mkdir(exist_ok=True)
(live / 'graph_out').mkdir(exist_ok=True)
# container paths: the memory service runs in its own container that shares the simulator's network namespace
cfg['store_dir'] = '/memory'  # a Docker volume (see docker-compose.hm3d.yaml), emptied by the memory service at every launch
cfg['yolo'].update(weights='/models/yoloe-26m-seg-pf.pt', cache_dir='/models', confidence=0.4)  # was 0.25: weak guesses became objects
cfg['robot'].update(service_url='http://127.0.0.1:8120', spool_dir='/tmp/observation-spool', observation_rate_hz=1.0,
                  min_translation_m=0.4, min_rotation_deg=25.0, max_idle_s=30.0)  # skip frames from the same viewpoint
if os.environ.get('QWEN_BASE_URL'):  # the model endpoint moves; its API key is read from QWEN_API_KEY by the service
    cfg['qwen']['base_url'] = os.environ.get('MEMORY_QWEN_URL', os.environ['QWEN_BASE_URL'])  # the memory service accepts only https or loopback
cfg['listen'].update(host='127.0.0.1', port=8120)
(live / 'config.json').write_text(json.dumps(cfg, indent=2) + '\n')

params = (root / 'configs/scene_graph/world_hm3d.yaml').read_text()
params = re.sub(r"(?m)^    binding_json: .*$", "    binding_json: '" + json.dumps(cfg['binding']) + "'", params, count=1)
params = params.replace('map_topic: /remap/map', 'map_topic: /map')  # /remap/map came from the old workspace; nothing publishes it here
if os.environ.get('QWEN_BASE_URL'):  # scene-graph enrichment: crops and regions described by Qwen (key from QWEN_API_KEY in the environment)
    params = params.replace('qwen_enabled: false', 'qwen_enabled: true').replace("qwen_base_url: ''", "qwen_base_url: '" + os.environ['QWEN_BASE_URL'] + "'")
# the first output_dir after binding_json belongs to the scene_graph node
head, sep, tail = params.partition("    binding_json:")
tail = re.sub(r"(?m)^    output_dir: ''$", "    output_dir: /rob7/.hm3d_live/graph_out/" + epoch, tail, count=1)  # the node refuses another epoch's folder
(live / 'world_hm3d.yaml').write_text(head + sep + tail)
print(epoch)
