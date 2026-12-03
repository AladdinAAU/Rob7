"""One explicit entry point for checks, service launch and bounded local live smoke."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import tempfile
import threading
import time
import urllib.request
from .runtime import load_config, make_memory


def live_smoke(cfg,image_path,output):
    """Real image/models, SYNTHETIC pinhole LiDAR. Never claims sensor accuracy."""
    import copy
    import cv2
    import numpy as np
    from .runtime import YoloDetector
    image=cv2.imread(str(image_path))
    if image is None:raise ValueError('smoke image not readable')
    detector=YoloDetector(cfg['yolo'])
    instances=detector(image)
    if not instances:raise RuntimeError('live detector found no objects')
    h,w=image.shape[:2];f=max(h,w)*.8
    points=[]
    for index,inst in enumerate(instances):
        yy,xx=np.nonzero(inst['mask']);selected=np.linspace(0,len(xx)-1,min(400,len(xx))).astype(int)
        z=2.+index*.5
        points.extend(zip((xx[selected]+.5-w/2)*z/f,(yy[selected]+.5-h/2)*z/f,np.full(len(selected),z)))
    xyz=np.array(points,dtype='<f4').tobytes()
    jpeg=cv2.imencode('.jpg',image)[1].tobytes()
    with tempfile.TemporaryDirectory(prefix='rob7-live-smoke-') as folder:
        if Path(folder).resolve().parent!=Path(tempfile.gettempdir()).resolve():
            raise ValueError('temporary validation directory boundary')
        settings=copy.deepcopy(cfg)
        settings['store_dir']=str(Path(folder)/'memory')
        settings['binding'].update(robot_id='synthetic_smoke',map_id='synthetic_scene',map_epoch='synthetic_epoch',
                                   clock_domain='unix_synchronized',clock_epoch='synthetic_clock')
        settings['clock_source']='system'
        memory=make_memory(settings,detector=detector)
        from .service import make_http_server
        from .upload import Spool,Uploader
        import secrets
        token=secrets.token_hex(16)
        server=make_http_server(memory,token)
        worker=threading.Thread(target=server.serve_forever,daemon=True);worker.start()
        spool=Spool(Path(folder)/'upload-spool')
        uploader=Uploader(f'http://127.0.0.1:{server.server_port}',token)
        t0=time.perf_counter()
        try:
            for _ in range(4):
                session,seq=spool.reserve()
                t=time.time_ns();identity=np.eye(4).reshape(-1).tolist()
                def tf(target,source):
                    return dict(target=target,source=source,stamp_ns=t,valid_from_ns=t,valid_to_ns=t,matrix=identity)
                manifest=dict(schema_version=1,**settings['binding'],session_id=session,sequence=seq,
                    stamp_ns=t,expires_ns=t+10_000_000_000,
                    calibration=dict(id='synthetic_pinhole',revision='synthetic1',frame='camera_optical',width=w,height=h,
                        K=[f,0,w/2,0,f,h/2,0,0,1],D=[],distortion_model='plumb_bob',valid_from_ns=t,valid_to_ns=t+10_000_000_000),
                    rgb=dict(frame='camera_optical',width=w,height=h,encoding='jpeg'),
                    scans=[dict(id=f'synthetic_scan_{seq}',frame='lidar',start_ns=t,end_ns=t,pose_ns=t,
                        timing='declared_midpoint',point_count=len(xyz)//12,T_camera_lidar=tf('camera_optical','lidar'))],
                    T_map_camera=tf('map','camera_optical'))
                spool.enqueue(manifest,[jpeg,xyz])
                spool.send_one(uploader,time.time_ns())
                if seq<3:time.sleep(.26)
            preferred=next((o for o in memory.objects()['objects'] if o['label']=='bus'),memory.objects()['objects'][0])
            body=json.dumps(dict(request_id='live_smoke',map_id='synthetic_scene',map_epoch='synthetic_epoch',
                                 text=preferred['label'],object_ids=[preferred['id']],second_look=True,timeout_s=8.)).encode()
            req=urllib.request.Request(f'http://127.0.0.1:{server.server_port}/v1/queries',data=body,
                                       headers={'Authorization':'Bearer '+token,'Content-Type':'application/json'})
            with urllib.request.urlopen(req,timeout=10) as response:query=json.loads(response.read(65536))
        finally:
            server.shutdown();server.server_close();worker.join(3)
        state=memory.objects()
        report=dict(scope='real cached YOLOE + Qwen; synthetic LiDAR/calibration; no robot movement',
                    transport='bounded upload spool and authenticated loopback HTTP',
                    detector=detector.provenance,elapsed_s=round(time.perf_counter()-t0,3),
                    live_detections=[dict(label=i['label'],score=i['score']) for i in instances],
                    object_count=len(state['objects']),section_count=len(state['sections']),
                    frame_count=len(state['frames']),query=query,model_usage=memory.annotator.client.stats.summary())
        report['tracked_geometry']=[dict(id=o['id'],label=o['label'],geometry_revision=o['geometry_revision'],
                                          position=o['position'],observations=o['n_obs']) for o in state['objects']]
        if query['method']!='vlm':
            report['rejected_model_text']=getattr(memory.annotator.client,'last_response','')
        output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
        output.write_text(json.dumps(report,indent=2),encoding='utf-8')
        if query['method']!='vlm':
            raise RuntimeError(f'live query did not validate: {query.get("model_status")}; report: {output}')
        return report


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['check','serve','smoke','query'])
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--allow-live',action='store_true')
    parser.add_argument('--image',type=Path)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--text')
    args=parser.parse_args(argv)
    cfg=load_config(args.config)
    if args.action=='check':
        paths=[cfg['yolo']['weights']]
        if cfg['yolo'].get('mode','text')=='text':
            paths.append(str(Path(cfg['yolo']['cache_dir'])/'mobileclip_blt.ts'))
        missing=[p for p in paths if not Path(p).is_file()]
        if missing:raise FileNotFoundError('missing local model files: '+', '.join(missing))
        print(json.dumps(dict(configuration='PASS',model_files='present',model_execution='not_started',
                              robot_capture_ready=cfg['robot']['acquisition_timing_confirmed'],
                              clock_source=cfg['clock_source'],map_epoch=cfg['binding']['map_epoch'])))
        return 0
    if args.action=='query':
        if not args.text:parser.error('--text required')
        token=os.environ.get('SEMANTIC_MEMORY_TOKEN','')
        body=json.dumps(dict(request_id='manual_query',map_id=cfg['binding']['map_id'],
            map_epoch=cfg['binding']['map_epoch'],text=args.text,second_look=args.allow_live)).encode()
        scheme='https' if cfg['listen']['tls_cert'] else 'http'
        url=f"{scheme}://{cfg['listen']['host']}:{cfg['listen']['port']}/v1/queries"
        req=urllib.request.Request(url,data=body,headers={'Authorization':'Bearer '+token,'Content-Type':'application/json'})
        with urllib.request.urlopen(req,timeout=10) as reply:print(reply.read(65536).decode())
        return 0
    if not args.allow_live:parser.error('serve/smoke require explicit --allow-live')
    if args.action=='smoke':
        if not args.image or not args.output:parser.error('smoke requires --image and --output')
        report=live_smoke(cfg,args.image,args.output)
        print(json.dumps({k:report[k] for k in ('scope','elapsed_s','object_count','section_count','frame_count')}))
        return 0
    token=os.environ.get('SEMANTIC_MEMORY_TOKEN','')
    if len(token)<16:raise ValueError('SEMANTIC_MEMORY_TOKEN of at least 16 characters required')
    clock_node=None;clock_thread=None
    if cfg['clock_source']=='ros':
        import rclpy
        from rclpy.node import Node
        from rclpy.parameter import Parameter
        from rclpy.executors import ExternalShutdownException
        rclpy.init()
        clock_node=Node('offboard_memory_clock',parameter_overrides=[Parameter('use_sim_time',value=True)])
        def spin_clock():
            try:rclpy.spin(clock_node)
            except ExternalShutdownException:pass
        clock_thread=threading.Thread(target=spin_clock,daemon=True);clock_thread.start()
    try:
        now=(lambda:clock_node.get_clock().now().nanoseconds) if clock_node else time.time_ns
        memory=make_memory(cfg,now_ns=now)
        from .service import make_http_server
        listen=cfg['listen']
        server=make_http_server(memory,token,listen['port'],host=listen['host'],
                                tls_cert=listen['tls_cert'] or None,tls_key=listen['tls_key'] or None)
        print(json.dumps(dict(ready=True,host=listen['host'],port=listen['port'],map_epoch=cfg['binding']['map_epoch'])),flush=True)
        try:server.serve_forever()
        except KeyboardInterrupt:pass
        finally:server.server_close()
    finally:
        if clock_node:
            rclpy.try_shutdown();clock_thread.join(2);clock_node.destroy_node()
    return 0


if __name__=='__main__':
    raise SystemExit(main())
