"""Explicit local-model construction and validated launch settings; no import side effects."""
from __future__ import annotations
import json
import math
import os
from pathlib import Path
import time
from urllib.parse import urlsplit
from .contract import identifier


def load_config(path):
    path=Path(path).resolve()
    cfg=json.loads(path.read_text(encoding='utf-8'))
    required={'schema_version','binding','store_dir','listen','yolo','qwen','sections','clock_source','robot'}
    if set(cfg)!=required or type(cfg['schema_version']) is not int or cfg['schema_version']!=1:
        raise ValueError('unsupported launch configuration')
    binding=cfg['binding']
    if set(binding)!={'robot_id','map_id','map_epoch','localization_revision','clock_domain','clock_epoch'}:
        raise ValueError('invalid launch binding')
    for value in binding.values():identifier(value)
    if binding['clock_domain'] not in ('unix_synchronized','ros_sim'):
        raise ValueError('unsupported clock domain')
    if cfg['clock_source'] not in ('system','ros') or (binding['clock_domain']=='ros_sim')!=(cfg['clock_source']=='ros'):
        raise ValueError('simulation clock requires the ROS clock source')
    section=cfg['sections']
    section_required={'revision','tile_size_m','anchor_x','anchor_y','anchor_yaw'}
    if not isinstance(section,dict) or not section_required <= set(section) or set(section)-section_required-{'voxel_size_m','coverage_distance_m','min_new_voxels'}:
        raise ValueError('invalid section settings')
    identifier(section['revision'])
    from .sections import SectionGrid
    SectionGrid(binding['map_epoch'],**section)
    if any(type(section[k]) not in (int,float) or not math.isfinite(section[k]) for k in
           ('tile_size_m','anchor_x','anchor_y','anchor_yaw')) or section['tile_size_m']<=0:
        raise ValueError('invalid section geometry')
    robot=cfg['robot']
    if (not isinstance(robot,dict) or type(robot.get('acquisition_timing_confirmed')) is not bool
            or type(robot.get('observation_rate_hz')) not in (int,float) or not .1<=robot['observation_rate_hz']<=10
            or type(robot.get('scan_duration_s')) not in (int,float) or not 0<=robot['scan_duration_s']<=.1):
        raise ValueError('invalid robot capture settings')
    if set(cfg['listen'])!={'host','port','tls_cert','tls_key'} or type(cfg['listen']['port']) is not int or not 1024<=cfg['listen']['port']<=65535:
        raise ValueError('invalid listen configuration')
    listen=cfg['listen']
    if not isinstance(listen['host'],str) or not listen['host'] or bool(listen['tls_cert'])!=bool(listen['tls_key']):
        raise ValueError('invalid listen host/TLS pair')
    if listen['host'] not in ('127.0.0.1','localhost','::1') and not listen['tls_cert']:
        raise ValueError('non-loopback service requires TLS')
    yolo=cfg['yolo']
    if set(yolo)-{'mode'}!={'weights','cache_dir','device','half','vocabulary','confidence','imgsz'}:
        raise ValueError('invalid YOLO configuration')
    mode=yolo.get('mode','text')
    if mode not in ('text','prompt_free'):
        raise ValueError('invalid detector mode')
    if mode=='prompt_free' and yolo['vocabulary']!=[]:
        raise ValueError('prompt_free mode requires an empty prompt vocabulary')
    if mode=='text' and (not isinstance(yolo['vocabulary'],list) or not 1<=len(yolo['vocabulary'])<=120 or any(
            not isinstance(v,str) or not 0<len(v)<=120 for v in yolo['vocabulary'])):
        raise ValueError('invalid detector vocabulary')
    if type(yolo['half']) is not bool or type(yolo['confidence']) not in (int,float) or not 0<yolo['confidence']<1:
        raise ValueError('invalid detector settings')
    if type(yolo['imgsz']) is not int or not 320<=yolo['imgsz']<=1280 or yolo['imgsz']%32:
        raise ValueError('invalid detector image size')
    if set(cfg['qwen'])!={'base_url','model','revision','api_key_env','context_tokens'}:
        raise ValueError('invalid Qwen settings')
    qwen=cfg['qwen']
    if (any(not isinstance(qwen[k],str) or not 0<len(qwen[k])<=120 for k in ('model','revision','api_key_env'))
            or type(qwen['context_tokens']) is not int or not 2048<=qwen['context_tokens']<=32768):
        raise ValueError('invalid model identity/context settings')
    u=urlsplit(cfg['qwen']['base_url'])
    if (u.scheme not in ('http','https') or not u.hostname or u.username or u.password or u.query or u.fragment
            or u.scheme=='http' and u.hostname not in ('127.0.0.1','localhost','::1')):
        raise ValueError('Qwen requires HTTPS except loopback, without URL credentials')
    for group,key in ((cfg,'store_dir'),(yolo,'weights'),(yolo,'cache_dir'),(cfg['listen'],'tls_cert'),(cfg['listen'],'tls_key')):
        value=group[key]
        if not isinstance(value,str):raise ValueError('invalid path setting')
        if value:
            expanded=os.path.expanduser(os.path.expandvars(value))
            if '$' in expanded:raise ValueError(f'unresolved environment variable: {key}')
            p=Path(expanded)
            group[key]=str((path.parent/p).resolve() if not p.is_absolute() else p.resolve())
    return cfg


class YoloDetector:
    """Uses the selected existing YOLOE implementation, with no implicit downloads."""
    def __init__(self,settings):
        from x30_perception.backends import YoloeBackend, YoloePromptFreeBackend
        mode=settings.get('mode','text')
        if mode not in ('text','prompt_free'):
            raise ValueError('invalid detector mode')
        weights,cache=Path(settings['weights']),Path(settings['cache_dir'])
        if not weights.is_file() or (mode=='text' and not (cache/'mobileclip_blt.ts').is_file()):
            raise FileNotFoundError('YOLOE and mobileclip local weights are required')
        os.environ['YOLO_AUTOINSTALL']='false'
        os.environ['YOLO_OFFLINE']='true'
        os.environ['YOLO_CONFIG_DIR']=str(cache/'config')
        from ultralytics import settings as ultralytics_settings
        ultralytics_settings.update({'sync':False})
        self.settings=settings
        from .contract import digest, canonical
        self.provenance=dict(backend='yoloe' if mode=='text' else 'yoloe_prompt_free',
                             mode=mode,model_file=weights.name,weights_sha256=digest(weights.read_bytes()),
                             vocabulary=settings['vocabulary'],imgsz=settings['imgsz'],
                             device=settings['device'],half=settings['half'],
                             confidence=settings['confidence'])
        backend=YoloeBackend if mode=='text' else YoloePromptFreeBackend
        self.backend=backend(str(weights),str(cache),settings['device'],settings['half'])
        old=Path.cwd()
        try:
            self.backend.load()
            self.backend.prepare_vocab(settings['vocabulary'])
            if mode=='prompt_free':
                self.provenance['vocabulary_source']='checkpoint'
                self.provenance['vocabulary_size']=len(self.backend.model.names)
                self.provenance['vocabulary_sha256']=digest(canonical(self.backend.model.names))
        finally:
            os.chdir(old)  # Old backend uses cache CWD; restore before starting HTTP workers.

    def __call__(self,bgr):
        s=self.settings
        instances=self.backend.predict(bgr,s['vocabulary'],s['confidence'],s['imgsz'],.7,100)
        if any(i.mask is None or i.mask.shape!=bgr.shape[:2] for i in instances):
            raise ValueError('detector must return full-resolution segmentation masks')
        from .detection_filter import filter_instances
        return [dict(label=i.label,score=i.score,mask=i.mask) for i in filter_instances(instances,bgr.shape[:2])]


def make_memory(cfg,*,detector=None,client=None,now_ns=None):
    from .service import Memory
    from .sections import SectionGrid
    from x30_common.vlm_client import VLMClient
    if now_ns is None:
        if cfg['clock_source']!='system':
            raise ValueError('ROS capture clock must be injected by the ROS launcher')
        now_ns=time.time_ns
    if client is None:
        q=cfg['qwen']
        client=VLMClient(q['base_url'],q['model'],api_key=os.environ.get(q['api_key_env'],'none'),
                         max_retries=0,timeout_s=8.,context_tokens=q['context_tokens'])
    return Memory(cfg['store_dir'],detector or YoloDetector(cfg['yolo']),**cfg['binding'],now_ns=now_ns,
                  query_client=client,model_version=cfg['qwen']['revision'],
                  section_grid=SectionGrid(cfg['binding']['map_epoch'],**cfg['sections']))
