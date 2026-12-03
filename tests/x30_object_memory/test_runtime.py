import json
from pathlib import Path
import os
import subprocess
import sys
import pytest
from conftest import detector,BINDING
from x30_object_memory.runtime import load_config,make_memory,YoloDetector


def config_file(tmp_path):
    source=Path(__file__).resolve().parents[2]/'configs/semantic_memory.json'
    cfg=json.loads(source.read_text())
    weights=tmp_path/'weights.pt';weights.write_bytes(b'not a model; presence-only fixture')
    (tmp_path/'mobileclip_blt.ts').write_bytes(b'presence-only fixture')
    cfg['yolo'].update(weights=str(weights),cache_dir=str(tmp_path))
    cfg['store_dir']=str(tmp_path/'store')
    path=tmp_path/'config.json';path.write_text(json.dumps(cfg))
    return path,cfg


def test_check_action_is_static_and_does_not_load_fake_weights(tmp_path):
    path,cfg=config_file(tmp_path)
    env=dict(os.environ,PYTHONPATH=os.pathsep.join(sys.path),PYTHONDONTWRITEBYTECODE='1')
    result=subprocess.run([sys.executable,'-B','-m','x30_object_memory.cli','check','--config',str(path)],
                           env=env,capture_output=True,text=True,check=True)
    assert json.loads(result.stdout)['model_execution']=='not_started'
    assert not (tmp_path/'store').exists()
    result=subprocess.run([sys.executable,'-B','-m','x30_object_memory.cli','serve','--config',str(path)],
                           env=env,capture_output=True,text=True)
    assert result.returncode==2 and '--allow-live' in result.stderr


@pytest.mark.parametrize('change',[
    lambda c:c.update(schema_version=True),
    lambda c:c['listen'].update(host='0.0.0.0'),
    lambda c:c['qwen'].update(base_url='http://external.example/v1'),
    lambda c:c['qwen'].update(base_url='https://user:secret@example.com/v1'),
    lambda c:c['qwen'].update(context_tokens=1),
    lambda c:c['yolo'].update(mode='text',vocabulary=[]),
    lambda c:c['yolo'].update(mode='prompt_free',vocabulary=['chair']),
    lambda c:c['yolo'].update(mode='unknown'),
    lambda c:c['yolo'].update(imgsz=641),
    lambda c:c['binding'].update(clock_domain='ros_sim'),
    lambda c:c['sections'].update(tile_size_m=0),
    lambda c:c['robot'].update(observation_rate_hz=0),
    lambda c:c['robot'].update(acquisition_timing_confirmed='yes'),
])
def test_launch_config_rejects_unsafe_or_inconsistent_values(tmp_path,change):
    path,cfg=config_file(tmp_path);change(cfg);path.write_text(json.dumps(cfg))
    with pytest.raises(ValueError):load_config(path)


def test_injected_runtime_does_not_construct_models_and_ros_clock_is_explicit(tmp_path):
    path,cfg=config_file(tmp_path)
    cfg['binding']=BINDING;cfg['clock_source']='ros';path.write_text(json.dumps(cfg))
    cfg=load_config(path)
    with pytest.raises(ValueError,match='ROS capture clock'):
        make_memory(cfg,detector=detector,client=object())
    memory=make_memory(cfg,detector=detector,client=object(),now_ns=lambda:5_000_000_000)
    assert memory.objects()['revision']==0
    assert memory.annotator.model_version==cfg['qwen']['revision']


def test_missing_model_files_fail_before_any_auto_download(tmp_path):
    path,cfg=config_file(tmp_path)
    cfg['yolo']['weights']=str(tmp_path/'missing.pt')
    with pytest.raises(FileNotFoundError,match='local weights'):
        YoloDetector(cfg['yolo'])
