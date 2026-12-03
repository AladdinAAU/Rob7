"""Actual ROS message/TF/DDS tests; run in an isolated ROS domain, no robot nodes."""
import math
import time
from types import SimpleNamespace
import numpy as np
import pytest

rclpy = pytest.importorskip('rclpy')
pytest.importorskip('nav2_msgs')
from rclpy.parameter import Parameter
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.time import Time
from geometry_msgs.msg import TransformStamped
from nav2_msgs.msg import VoxelGrid
from nav_msgs.msg import Odometry
from sensor_msgs.msg import PointCloud2
from rob7_sysnav_bridge.node import SysnavInputBridge
from rob7_sysnav_bridge.core import decode_cloud


@pytest.fixture
def ros():
    rclpy.init()
    yield
    rclpy.try_shutdown()


def bridge(**overrides):
    values=dict(max_message_age_s=10., tf_cache_s=20., expected_voxel_frame='',
                lidar_topic='', odom_topic='')
    values.update(overrides)
    return SysnavInputBridge(parameter_overrides=[Parameter(k,value=v) for k,v in values.items()])


def tf(source, stamp, x=0., y=0., z=0., yaw=0.):
    out=TransformStamped();out.header.frame_id='map';out.child_frame_id=source;out.header.stamp=stamp
    out.transform.translation.x=float(x);out.transform.translation.y=float(y);out.transform.translation.z=float(z)
    out.transform.rotation.z=math.sin(yaw/2);out.transform.rotation.w=math.cos(yaw/2)
    return out


def voxels(stamp, frame='odom'):
    out=VoxelGrid();out.header.frame_id=frame;out.header.stamp=stamp
    out.size_x,out.size_y,out.size_z=2,1,2
    out.resolutions.x=.2;out.resolutions.y=.4;out.resolutions.z=.6
    out.data=[0x10003,0]  # occupied z0, unknown z1, two measured free voxels
    return out


def points(msg):
    fs=[dict(name=f.name,offset=f.offset,datatype=f.datatype,count=f.count) for f in msg.fields]
    return decode_cloud(msg.data,fs,msg.width,msg.height,msg.point_step,msg.row_step,msg.is_bigendian)[0]


def test_dds_voxel_to_two_transformed_clouds(ros):
    b=bridge();source=Node('voxel_test_source');sink=Node('voxel_test_sink');ex=SingleThreadedExecutor()
    for n in [b,source,sink]:ex.add_node(n)
    occupied,free=[],[]
    s1=sink.create_subscription(PointCloud2,'/sysnav_inputs/occupied_cloud',occupied.append,10)
    s2=sink.create_subscription(PointCloud2,'/sysnav_inputs/freespace_cloud',free.append,10)
    publisher=source.create_publisher(VoxelGrid,'/local_costmap/voxel_grid',10)
    stamp=b.get_clock().now().to_msg();b.buffer.set_transform_static(tf('odom',stamp,x=10,y=20,yaw=math.pi/2),'test')
    msg=voxels(stamp);deadline=time.monotonic()+5.;last_send=-1e9
    try:
        while time.monotonic()<deadline and not (occupied and free):
            if time.monotonic()-last_send>.1:publisher.publish(msg);last_send=time.monotonic()
            ex.spin_once(timeout_sec=.03)
        assert occupied and free
        assert occupied[0].header.frame_id=='map' and occupied[0].header.stamp==stamp
        np.testing.assert_allclose(points(occupied[0]),[[9.8,20.1,.3,0]],atol=1e-5)
        np.testing.assert_allclose(points(free[0]),[[9.8,20.3,.3,0],[9.8,20.3,.9,0]],atol=1e-5)
        assert b.status['voxel']['unknown']==1
        names=[topic for topic,_ in b.get_publisher_names_and_types_by_node(b.get_name(),b.get_namespace())]
        assert not any(t in names for t in ['/cmd_vel','/goal_pose','/navigation_boundary'])
    finally:
        ex.shutdown()
        for n in [sink,source,b]:n.destroy_node()


def test_exact_stamp_tf_waits_then_preserves_intensity(ros):
    b=bridge(lidar_topic='/test_lidar');captured=[];b.pub_scan=SimpleNamespace(publish=captured.append)
    try:
        stamp=b.get_clock().now().to_msg();late=Time(nanoseconds=Time.from_msg(stamp).nanoseconds+100_000_000).to_msg()
        b.buffer.set_transform(tf('sensor',late,x=20),'test')
        msg=b.cloud(np.array([[1,2,3,42]],np.float32),stamp);msg.header.frame_id='sensor'
        b.enqueue('lidar',msg);b.process_pending()
        assert not captured and len(b.pending['lidar'])==1  # latest TF would wrongly publish x=21
        b.buffer.set_transform(tf('sensor',stamp,x=10),'test');b.process_pending()
        assert len(captured)==1 and captured[0].header.stamp==stamp
        np.testing.assert_allclose(points(captured[0]),[[11,2,3,42]])
    finally:b.destroy_node()


def test_unknown_only_grid_emits_no_free_or_occupied_points(ros):
    b=bridge();oc,fc=[],[];b.pub_occupied=SimpleNamespace(publish=oc.append);b.pub_free=SimpleNamespace(publish=fc.append)
    try:
        msg=voxels(b.get_clock().now().to_msg(),'map');msg.data=[0xFFFF,0xFFFF]
        b.enqueue('voxel',msg);b.process_pending()
        assert len(oc)==len(fc)==1 and oc[0].width==fc[0].width==0
        assert b.status['voxel']['unknown']==4
    finally:b.destroy_node()


def test_zero_stamp_and_bad_grid_never_publish(ros):
    b=bridge();captured=[];b.pub_occupied=SimpleNamespace(publish=captured.append)
    try:
        msg=voxels(Time(nanoseconds=0).to_msg(),'map');b.enqueue('voxel',msg);b.process_pending()
        assert not captured and b.counts['voxel.rejected']==1
        msg=voxels(b.get_clock().now().to_msg(),'map');msg.data=[0]
        b.enqueue('voxel',msg);b.process_pending()
        assert not captured and b.counts['voxel.rejected']==2
    finally:b.destroy_node()


def test_pose_uses_exact_base_tf_not_relabelled_odom_pose(ros):
    b=bridge(odom_topic='/test_odom');captured=[];b.pub_pose=SimpleNamespace(publish=captured.append)
    try:
        stamp=b.get_clock().now().to_msg();b.buffer.set_transform(tf('base_link',stamp,x=3,y=4,z=5),'test')
        msg=Odometry();msg.header.frame_id='unrelated_odom_frame';msg.header.stamp=stamp;msg.pose.pose.position.x=999.
        b.enqueue('pose',msg);b.process_pending()
        assert captured and captured[0].pose.pose.position.x==3.
        assert captured[0].header.stamp==stamp and captured[0].child_frame_id=='base_link'
        assert captured[0].pose.covariance[0]==1e6 and captured[0].twist.covariance[0]==1e6
    finally:b.destroy_node()


def test_cloud_pair_requires_both_inputs_and_compatible_times(ros):
    b=bridge(input_mode='cloud_pair');oc,fc=[],[]
    b.pub_occupied=SimpleNamespace(publish=oc.append);b.pub_free=SimpleNamespace(publish=fc.append)
    try:
        ns=b.get_clock().now().nanoseconds
        old=b.cloud(np.array([[1,2,3]],np.float32),Time(nanoseconds=ns-200_000_000).to_msg())
        new=b.cloud(np.array([[4,5,6]],np.float32),Time(nanoseconds=ns).to_msg())
        b.enqueue('occupied',old);b.process_pending();assert not oc
        b.enqueue('free',new);b.process_pending();assert not oc and b.counts['occupied.rejected']==1
        b.enqueue('occupied',new);b.process_pending()
        assert len(oc)==len(fc)==1
        np.testing.assert_array_equal(points(oc[0]),[[4,5,6,0]])
    finally:b.destroy_node()


def test_duplicate_resolved_topics_refused(ros):
    with pytest.raises(ValueError,match='collision'):
        bridge(occupied_topic='/same',free_topic='/same')
