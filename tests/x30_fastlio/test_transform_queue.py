"""Delayed exact-stamp transforms must not discard otherwise usable sensor data."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

rclpy = pytest.importorskip('rclpy')
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan
from rclpy.time import Time
from tf2_ros import TransformException
from x30_fastlio.grid_mapper import GridMapper
from x30_fastlio.localizer import FastlioLocalizer


def stamp(seconds):
    return Time(seconds=seconds).to_msg()


def delayed_tf(available, calls):
    def lookup(target, source, when, *args):
        if when.nanoseconds and when.nanoseconds * 1e-9 > available[0] + 1e-8:
            raise TransformException('transform has not arrived yet')
        calls.append(when.nanoseconds)
        out = TransformStamped()
        out.header.stamp = when.to_msg()
        out.transform.rotation.w = 1.0
        return out
    return SimpleNamespace(lookup_transform=lookup)


@pytest.fixture
def ros_context():
    rclpy.init()
    yield
    rclpy.try_shutdown()


def test_mapper_retains_scans_until_exact_transform_arrives(ros_context, monkeypatch):
    node = GridMapper()
    now, available, calls = [1.0], [0.0], []
    try:
        monkeypatch.setattr(node, 'get_clock', lambda: SimpleNamespace(now=lambda: Time.from_msg(stamp(now[0]))))
        node.tf_buffer = delayed_tf(available, calls)
        node.grid.integrate = Mock()
        for tick in range(20):
            now[0] = 1.0 + tick * .1
            available[0] = now[0] - .3
            scan = LaserScan()
            scan.header.stamp, scan.header.frame_id = stamp(now[0]), 'base_link'
            scan.ranges, scan.range_min, scan.range_max = [2.0], .6, 20.0
            node.on_scan(scan)
            node.process_pending()
        assert node.grid.integrate.call_count >= 6
        assert node.grid.integrate.call_args.args[-1] == 20.0
        assert max(calls) <= round(available[0] * 1e9)
        assert len(node.pending) <= node.queue_limit
    finally:
        node.destroy_node()


def test_localizer_retries_odometry_when_sim_tf_arrives_later(ros_context, monkeypatch):
    node = FastlioLocalizer()
    now, available, calls = [1.0], [0.0], []
    try:
        monkeypatch.setattr(node, 'get_clock', lambda: SimpleNamespace(now=lambda: Time.from_msg(stamp(now[0]))))
        node.tf_buffer = delayed_tf(available, calls)
        node.broadcaster = SimpleNamespace(sendTransform=Mock())
        for tick in range(20):
            now[0] = 1.0 + tick * .1
            available[0] = now[0] - .01
            msg = Odometry()
            msg.header.stamp = stamp(now[0])
            msg.pose.pose.orientation.w = 1.0
            node.on_odometry(msg)
            node.process_pending()
        assert node.broadcaster.sendTransform.call_count >= 18
        sent = node.broadcaster.sendTransform.call_args_list
        stamps = [Time.from_msg(call.args[0].header.stamp).nanoseconds for call in sent]
        assert stamps == sorted(set(stamps))
        assert max(stamps) <= round(available[0] * 1e9)
    finally:
        node.destroy_node()


def test_mapper_queue_is_bounded_when_tf_never_arrives(ros_context, monkeypatch):
    node = GridMapper()
    try:
        monkeypatch.setattr(node, 'get_clock', lambda: SimpleNamespace(now=lambda: Time.from_msg(stamp(2.0))))
        node.tf_buffer = delayed_tf([0.0], [])
        for tick in range(100):
            scan = LaserScan()
            scan.header.stamp, scan.header.frame_id = stamp(1.0 + tick*.01), 'base_link'
            node.on_scan(scan)
        assert len(node.pending) == node.queue_limit
        assert node.dropped_queue == 100 - node.queue_limit
    finally:
        node.destroy_node()


def test_expired_scan_does_not_block_later_transformable_scan(ros_context, monkeypatch):
    node = GridMapper()
    try:
        monkeypatch.setattr(node, 'get_clock', lambda: SimpleNamespace(now=lambda: Time.from_msg(stamp(3.0))))

        def lookup(target, source, when):
            if when.nanoseconds == 1_000_000_000:
                raise TransformException('old transform unavailable')
            transform = TransformStamped()
            transform.transform.rotation.w = 1.0
            return transform

        node.tf_buffer = SimpleNamespace(lookup_transform=lookup)
        node.grid.integrate = Mock()
        for seconds in (1.0, 2.9):
            scan = LaserScan()
            scan.header.stamp, scan.header.frame_id = stamp(seconds), 'base_link'
            scan.ranges, scan.range_min, scan.range_max = [2.0], .6, 20.0
            node.on_scan(scan)
        node.process_pending()
        assert node.dropped_tf == 1
        assert node.grid.integrate.call_count == 1
        assert not node.pending
    finally:
        node.destroy_node()


def test_localizer_queue_keeps_original_jump_rejection(ros_context):
    node = FastlioLocalizer()
    try:
        node.tf_buffer = delayed_tf([10.0], [])
        node.broadcaster = SimpleNamespace(sendTransform=Mock())
        for seconds, x in ((1.0, 0.0), (2.0, 2.0)):
            msg = Odometry()
            msg.header.stamp = stamp(seconds)
            msg.pose.pose.orientation.w = 1.0
            msg.pose.pose.position.x = x
            node.on_odometry(msg)
        assert node.broadcaster.sendTransform.call_count == 2
        assert node.rejected == 1
        assert node.broadcaster.sendTransform.call_args.args[0].transform.translation.x == 0.0
    finally:
        node.destroy_node()
