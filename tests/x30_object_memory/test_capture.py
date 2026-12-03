import ast
import os
from pathlib import Path
import struct
import subprocess
import sys
from types import SimpleNamespace as NS
import pytest
from x30_observation_client.node import packed_xyz, matrix_from_transform, make_manifest, jpeg_from_image
from conftest import BINDING, IDENTITY
from x30_object_memory.contract import pack


@pytest.mark.parametrize('big',[False,True])
def test_padded_cloud_rows_are_not_points(big):
    end='>' if big else '<'
    row=struct.pack(end+'fff',1,2,3)+b'padding!'
    msg=NS(width=1,height=2,point_step=12,row_step=20,data=row+row,is_bigendian=big,
           fields=[NS(name=n,offset=i*4,datatype=7,count=1) for i,n in enumerate('xyz')])
    data,dropped=packed_xyz(msg)
    assert struct.unpack('<ffffff',data)==(1,2,3,1,2,3) and dropped==0
    msg.row_step=11
    with pytest.raises(ValueError,match='row'):
        packed_xyz(msg)


def test_tf_quaternion_direction_and_no_normalization_of_bad_pose():
    transform=NS(rotation=NS(x=0,y=0,z=0,w=1),translation=NS(x=1,y=2,z=3))
    assert matrix_from_transform(transform)[3:12:4]==[1,2,3]
    transform.rotation.w=0
    with pytest.raises(ValueError):
        matrix_from_transform(transform)


def test_robot_imports_are_lightweight_and_no_motion_publishers():
    code='''
import sys
import x30_object_memory.contract, x30_object_memory.upload
import x30_observation_client.node
assert not any(n.split('.')[0] in {'numpy','cv2','torch','ultralytics','rclpy','fastapi'} for n in sys.modules)
'''
    env=dict(os.environ,PYTHONPATH=os.pathsep.join(sys.path))
    subprocess.run([sys.executable,'-c',code],env=env,check=True)
    import x30_observation_client.node as node
    tree=ast.parse(Path(node.__file__).read_text())
    assert not any(isinstance(n,ast.Attribute) and n.attr in
                   {'create_publisher','create_client','create_action_client'} for n in ast.walk(tree))


def test_capture_metadata_image_and_scan_preserve_acquisition_boundary():
    header=NS(stamp=NS(sec=1,nanosec=0),frame_id='optical')
    image=NS(header=header,width=32,height=32,encoding='bgr8',step=32*3,data=bytes([10,20,30])*32*32)
    info=NS(header=header,width=32,height=32,k=[30.,0,16,0,30.,16,0,0,1],d=[],distortion_model='plumb_bob')
    cloud=NS(header=NS(stamp=NS(sec=1,nanosec=0),frame_id='lidar'))
    m=make_manifest(BINDING,image,info,cloud,session_id='s',sequence=0,scan_duration_ns=0,
                    T_map_camera=IDENTITY,T_camera_lidar=IDENTITY)
    b=pack(m,[jpeg_from_image(image),struct.pack('<fff',0,0,2)])
    assert b.manifest['stamp_ns']==1_000_000_000
    assert b.manifest['calibration']['revision']==m['calibration']['revision']
    assert b.manifest['T_map_camera']['stamp_ns']==b.manifest['stamp_ns']
    info.header=NS(stamp=NS(sec=3,nanosec=0),frame_id='optical')
    with pytest.raises(ValueError,match='stale'):
        make_manifest(BINDING,image,info,cloud,session_id='s',sequence=1,scan_duration_ns=0,
                      T_map_camera=IDENTITY,T_camera_lidar=IDENTITY)
