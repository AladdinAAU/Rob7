"""Actual ROS adapter with synthetic publishers and CPU masks, isolated localhost domain.

Skipped where ROS is not installed. Never starts a simulator or movement publisher.
"""
import os
os.environ['ROS_DOMAIN_ID']='172'
os.environ['ROS_LOCALHOST_ONLY']='1'
import pytest
rclpy=pytest.importorskip('rclpy')
import json
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
import cv2
import numpy as np
import yaml
from geometry_msgs.msg import TransformStamped
from sensor_msgs.msg import Image,CameraInfo,PointCloud2,PointField
from tf2_ros import StaticTransformBroadcaster
from x30_object_memory.service import Memory,make_http_server


@pytest.mark.parametrize('mode',['executable','launch_json','slow_detector','no_lidar','lidar_tf'])
def test_actual_ros_capture_to_persistent_json(tmp_path,mode):
    binding=dict(robot_id='robot',map_id='lab',map_epoch='epoch1',localization_revision='loc1',
                 clock_domain='unix_synchronized',clock_epoch='clock1')
    def detector(image):
        if mode=="slow_detector":time.sleep(1.5)
        mask=np.zeros(image.shape[:2],bool);mask[30:70,30:70]=True
        return [dict(label='chair',score=.9,mask=mask)]
    memory=Memory(tmp_path/'store',detector,**binding,now_ns=time.time_ns)
    token='isolated-cpu-ros-test-token'
    server=make_http_server(memory,token)
    http_thread=threading.Thread(target=server.serve_forever,daemon=True);http_thread.start()
    params=dict(binding,service_url=f'http://127.0.0.1:{server.server_port}',spool_dir=str(tmp_path/'spool'),
                acquisition_timing_confirmed=True,scan_duration_s=0.,observation_rate_hz=4.)
    config=tmp_path/'client.yaml';config.write_text(yaml.safe_dump({'observation_client':{'ros__parameters':params}}))
    env=dict(os.environ,SEMANTIC_MEMORY_TOKEN=token,PYTHONDONTWRITEBYTECODE='1')
    entry=[os.environ['ROB7_TEST_CLIENT_EXECUTABLE']] if os.environ.get('ROB7_TEST_CLIENT_EXECUTABLE') else [
        sys.executable,'-c','from x30_observation_client.node import main; main()']
    if mode=='launch_json':
        launch_config=tmp_path/'launch.json'
        launch_config.write_text(json.dumps(dict(binding=binding,robot={k:v for k,v in params.items() if k not in binding})))
        command=['ros2','launch','x30_observation_client','observation.launch.py','config_file:='+str(launch_config)]
    else:
        command=[*entry,'--ros-args','--params-file',str(config)]
    child=subprocess.Popen(command,env=env,
                           stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    rclpy.init();node=rclpy.create_node('isolated_capture_test')
    broadcast=StaticTransformBroadcaster(node)
    transforms=[]
    for parent,frame in [('map','odom'),('odom','camera_optical'),('odom','lidar')]:
        if mode=='lidar_tf' and frame=='lidar':continue
        tf=TransformStamped();tf.header.frame_id=parent;tf.child_frame_id=frame;tf.transform.rotation.w=1.
        transforms.append(tf)
    broadcast.sendTransform(transforms)
    rgb=node.create_publisher(Image,'/camera/color/image_raw',10)
    info=node.create_publisher(CameraInfo,'/camera/color/camera_info',10)
    lidar=node.create_publisher(PointCloud2,'/lidar_points',10)
    image=np.zeros((100,100,3),np.uint8);image[30:70,30:70]=[20,30,220]
    xyz=np.array([[x,y,2.] for x in np.linspace(-.3,.3,9) for y in np.linspace(-.3,.3,9)],'<f4')
    output=''
    try:
        deadline=time.monotonic()+12
        while time.monotonic()<deadline and child.poll() is None:
            stamp=node.get_clock().now().to_msg()
            camera=CameraInfo();camera.header.frame_id='camera_optical';camera.header.stamp=stamp
            camera.width=100;camera.height=100;camera.k=[80.,0.,50.,0.,80.,50.,0.,0.,1.];camera.distortion_model='plumb_bob'
            frame=Image();frame.header=camera.header;frame.width=100;frame.height=100;frame.encoding='bgr8';frame.step=300;frame.data=image.tobytes()
            cloud=PointCloud2();cloud.header.stamp=stamp;cloud.header.frame_id='lidar';cloud.width=81;cloud.height=1
            cloud.point_step=12;cloud.row_step=81*12;cloud.data=xyz.tobytes();cloud.is_dense=True
            cloud.fields=[PointField(name=n,offset=i*4,datatype=7,count=1) for i,n in enumerate('xyz')]
            # The live simulator delivers merged LiDAR after RGB. The client must
            # retry its latest image on that arrival, retaining the skew limit.
            info.publish(camera);rgb.publish(frame)
            time.sleep(.15)
            if mode!='no_lidar':lidar.publish(cloud)
            time.sleep(.15)
            rclpy.spin_once(node,timeout_sec=.05)
            state=memory.store.state or dict(revision=0,objects=[])  # do not block sensor publishing on the detector lock
            if mode in ('no_lidar','lidar_tf'):
                captures=list((Path(str(tmp_path/'spool')+'_archive')/'records').glob('*.json'))
                if len(captures)>=8:break
                continue
            if state['revision']>=4 and state['objects'][0]['n_obs']>=4:
                break
        state=memory.objects()
        if mode in ('no_lidar','lidar_tf'):
            records=[json.loads(p.read_text()) for p in captures]
            assert len(records)>=8 and state['revision']==0 and state['objects']==[]
            assert all(r['grounding_status_at_capture']=='deferred' and
                       r['association_status']=='awaiting_detection' and
                       r['acquisition_T_map_camera']['stamp_ns']==r['stamp_ns']
                       for r in records)
            assert not node.get_publishers_info_by_topic('/cmd_vel')
            return
        assert state['revision']>=4
        assert state['objects'][0]['status']=='confirmed' and state['objects'][0]['id']==1
        assert np.allclose(state['objects'][0]['position'],[0,0,2],atol=.02)
        assert state['sections']=={} and state['frames']
        assert len(list((Path(str(tmp_path/'spool')+'_archive')/'records').glob('*.json')))>=4
        if mode=='slow_detector':
            captures=len(list((Path(str(tmp_path/'spool')+'_archive')/'records').glob('*.json')))
            assert captures >= state['revision']+4  # RGB recording advances while HTTP/detection blocks
        assert not node.get_publishers_info_by_topic('/cmd_vel')
        print(json.dumps(dict(platform='WSL Ubuntu 22.04 ROS Humble',observations=state['revision'],
                              objects=len(state['objects']),sections=len(state['sections']),motion_publishers=0)))
    finally:
        child.send_signal(signal.SIGINT)
        try:output=child.communicate(timeout=8)[0]
        except subprocess.TimeoutExpired:child.kill();output=child.communicate()[0]
        node.destroy_node();rclpy.shutdown()
        server.shutdown();server.server_close();http_thread.join(3)
        if child.returncode not in (0,-signal.SIGINT) or not list((Path(str(tmp_path/'spool')+'_archive')/'records').glob('*.json')):
            print(output)
