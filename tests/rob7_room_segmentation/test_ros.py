import time
import json
import numpy as np
import pytest
rclpy=pytest.importorskip('rclpy')
from rclpy.node import Node
from rclpy.executors import SingleThreadedExecutor
from rclpy.qos import QoSProfile,DurabilityPolicy,ReliabilityPolicy
from nav_msgs.msg import OccupancyGrid
from sensor_msgs.msg import PointCloud2,PointField,Image
from std_msgs.msg import String
from geometry_msgs.msg import TransformStamped
from rob7_room_segmentation.node import RoomSegmentation

def test_live_dds_map_lidar_publish_regions_and_reject_zero_stamp():
    rclpy.init(args=['--ros-args','-p','point_stride:=1','-p','scan_period_s:=0.01',
        '-p','voxel_xy_m:=0.1','-p','update_period_s:=0.1'])
    room=RoomSegmentation();probe=Node('room_test_probe');executor=SingleThreadedExecutor()
    executor.add_node(room);executor.add_node(probe)
    qos=QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL,reliability=ReliabilityPolicy.RELIABLE)
    maps=probe.create_publisher(OccupancyGrid,'/map',qos)
    clouds=probe.create_publisher(PointCloud2,'/lidar_points',10)
    received=[];probe.create_subscription(String,'/room_segmentation/regions',lambda m:received.append(json.loads(m.data)),qos)
    images=[];probe.create_subscription(Image,'/room_segmentation/labels',images.append,qos)
    tf=TransformStamped();tf.header.frame_id='map';tf.child_frame_id='test_lidar';tf.transform.rotation.w=1.
    room.tf.set_transform_static(tf,'test')
    m=OccupancyGrid();m.header.frame_id='map';m.info.resolution=.1;m.info.width=100;m.info.height=80;m.info.origin.orientation.w=1.
    cells=np.zeros((80,100),np.int8);cells[:2]=100;cells[-2:]=100;cells[:,:2]=100;cells[:,-2:]=100;m.data=cells.ravel().tolist()
    points=[]
    for z in np.arange(.85,2.0,.1):
        for x in np.arange(.15,9.9,.1):points.extend([[x,.15,z],[x,7.85,z]])
        for y in np.arange(.15,7.9,.1):points.extend([[.15,y,z],[9.85,y,z]])
    points=np.asarray(points,np.float32)
    cloud=PointCloud2();cloud.header.frame_id='test_lidar';cloud.height=1;cloud.width=len(points);cloud.point_step=12;cloud.row_step=len(points)*12
    cloud.fields=[PointField(name=name,offset=i*4,datatype=PointField.FLOAT32,count=1) for i,name in enumerate(['x','y','z'])];cloud.data=points.tobytes()
    try:
        deadline=time.monotonic()+8;sent=0
        while time.monotonic()<deadline and not any(r['regions'] for r in received):
            maps.publish(m);cloud.header.stamp=probe.get_clock().now().to_msg();clouds.publish(cloud);sent+=1
            for _ in range(5):executor.spin_once(timeout_sec=.02)
        assert room.evidence.scans>=2 and any(r['regions'] for r in received)
        for _ in range(10):executor.spin_once(timeout_sec=.01)
        assert images and received[-1]['label_image']['shape']==[80,100]
        image_stamps={i.header.stamp.sec*1_000_000_000+i.header.stamp.nanosec for i in images}
        assert any(r['stamp_ns'] in image_stamps for r in received)
        before=room.counters['rejected'];cloud.header.stamp.sec=0;cloud.header.stamp.nanosec=0;room.on_cloud(cloud)
        assert room.counters['rejected']==before+1
        assert room.labels_pub.topic_name=='/room_segmentation/labels'
        assert received[-1]['room_count_verified'] is False
    finally:
        executor.shutdown();room.destroy_node();probe.destroy_node();rclpy.try_shutdown()
