"""Explicit geometry-only adapter; output timestamps always remain acquisition time.

Does not launch SysNav, change TF, infer free space, run perception or publish motion.
"""
from collections import Counter, deque
import time
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.time import Time
from rclpy.duration import Duration
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from rcl_interfaces.msg import SetParametersResult
from nav2_msgs.msg import VoxelGrid
from nav_msgs.msg import Odometry
from sensor_msgs.msg import PointCloud2, PointField
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from tf2_ros import Buffer, TransformListener, TransformException
from .configuration import DEFAULTS, validate
from .core import decode_voxels, decode_cloud, transform_matrix, transform_points, stamp_ns, StreamGate


class SysnavInputBridge(Node):
    """Republishes Nav2 voxel states and clouds as measured SysNav inputs, gated by acquisition time."""
    def __init__(self, **kwargs):
        super().__init__('sysnav_input_bridge', **kwargs)
        for key, value in DEFAULTS.items():
            self.declare_parameter(key, value)
        # Catch misspelled YAML overrides instead of silently using a default topic.
        unknown = set(getattr(self, '_parameter_overrides', {})) - set(DEFAULTS) - {'use_sim_time'}
        if unknown:
            raise ValueError('unknown adapter parameters: ' + ', '.join(sorted(unknown)))
        self.cfg = validate({k: self.get_parameter(k).value for k in DEFAULTS})
        c = self.cfg
        self.gate = StreamGate(c['max_message_age_s'], c['future_tolerance_s'])
        self.buffer = Buffer(cache_time=Duration(seconds=c['tf_cache_s']))
        self.listener = TransformListener(self.buffer, self)
        reliability = ReliabilityPolicy.BEST_EFFORT if c['input_reliability'] == 'best_effort' else ReliabilityPolicy.RELIABLE
        sensor_qos = QoSProfile(depth=c['queue_size'], reliability=reliability)
        voxel_qos = QoSProfile(depth=c['queue_size'], reliability=reliability,
            durability=DurabilityPolicy.TRANSIENT_LOCAL if c['voxel_durability'] == 'transient_local' else DurabilityPolicy.VOLATILE)
        output_keys = ['occupied_topic', 'free_topic', 'registered_scan_topic', 'state_estimation_topic', 'diagnostics_topic']
        input_keys = ['voxel_topic'] if c['input_mode'] == 'nav2_voxel_grid' else ['input_occupied_topic', 'input_free_topic']
        input_keys += [k for k in ('lidar_topic', 'odom_topic') if c[k]]
        outputs = [self.resolve_topic_name(c[k]) for k in output_keys]
        inputs = [self.resolve_topic_name(c[k]) for k in input_keys]
        if len(set(outputs)) != len(outputs) or len(set(inputs)) != len(inputs) or set(inputs) & set(outputs):
            raise ValueError('input/output topic collision after remapping; refusing feedback loop')
        self.pub_occupied = self.create_publisher(PointCloud2, c['occupied_topic'], 5)
        self.pub_free = self.create_publisher(PointCloud2, c['free_topic'], 5)
        self.pub_scan = self.create_publisher(PointCloud2, c['registered_scan_topic'], 5)
        self.pub_pose = self.create_publisher(Odometry, c['state_estimation_topic'], 5)
        self.pub_diagnostics = self.create_publisher(DiagnosticArray, c['diagnostics_topic'], 5)
        self.pending, self.status, self.counts, self.last_warning = {}, {}, Counter(), {}
        self.subscriptions_ = []
        streams = [('voxel', VoxelGrid, 'voxel_topic')] if c['input_mode'] == 'nav2_voxel_grid' else [
            ('occupied', PointCloud2, 'input_occupied_topic'), ('free', PointCloud2, 'input_free_topic')]
        streams += [(s, typ, key) for s, typ, key in [('lidar', PointCloud2, 'lidar_topic'), ('pose', Odometry, 'odom_topic')] if c[key]]
        for stream, typ, key in streams:
            self.pending[stream] = deque()
            self.status[stream] = dict(message='waiting for input', level=DiagnosticStatus.WARN, stamp_ns=0)
            self.subscriptions_.append(self.create_subscription(typ, c[key],
                lambda msg, stream=stream: self.enqueue(stream, msg), voxel_qos if stream == 'voxel' else sensor_qos))
        self.timer = self.create_timer(.02, self.process_pending)
        self.diagnostic_timer = self.create_timer(1., self.diagnostics)
        self.add_on_set_parameters_callback(self.fixed_parameters)
        self.get_logger().info('Input mode=' + c['input_mode'] + '; outputs in ' + c['target_frame'] +
                               '; acquisition stamps preserved; no navigation publishers')

    @staticmethod
    def fixed_parameters(parameters):
        return SetParametersResult(successful=False, reason='adapter parameters are startup-only; restart with the edited YAML')

    def enqueue(self, stream, msg):
        q = self.pending[stream]
        self.counts[stream + '.received'] += 1
        if len(q) >= self.cfg['queue_size']:
            q.popleft()
            self.reject(stream, 'bounded queue full; oldest input dropped')
        q.append((msg, time.monotonic()))

    def reject(self, stream, reason):
        self.counts[stream + '.rejected'] += 1
        self.status[stream].update(level=DiagnosticStatus.WARN, message=reason)
        now = time.monotonic()
        if now - self.last_warning.get(stream, -1e9) >= 5.:
            self.get_logger().warning(stream + ': ' + reason)
            self.last_warning[stream] = now

    def matrix(self, source, stamp):
        if not source or source.startswith('/'):
            raise ValueError('missing/invalid source frame_id')
        if source == self.cfg['target_frame']:
            return np.eye(4)
        tf = self.buffer.lookup_transform(self.cfg['target_frame'], source, Time.from_msg(stamp))
        t, q = tf.transform.translation, tf.transform.rotation
        return transform_matrix([t.x, t.y, t.z], [q.x, q.y, q.z, q.w])

    def prepare(self, stream, item):
        msg = item[0]
        when = stamp_ns(msg.header.stamp)
        self.gate.check(stream, when, self.get_clock().now().nanoseconds)
        expected = self.cfg['expected_voxel_frame' if stream == 'voxel' else 'expected_lidar_frame'] if stream in ('voxel', 'lidar') else ''
        if expected and msg.header.frame_id != expected:
            raise ValueError('source frame changed: expected ' + expected + ', received ' + msg.header.frame_id)
        return when

    def cloud(self, points, stamp):
        """Build a PointCloud2 (x, y, z, intensity) from an Nx3 or Nx4 array."""
        xyzi = np.zeros((len(points), 4), dtype='<f4')
        xyzi[:, :points.shape[1]] = points
        msg = PointCloud2()
        msg.header.frame_id, msg.header.stamp = self.cfg['target_frame'], stamp
        msg.height, msg.width = 1, len(points)
        msg.fields = [PointField(name=name, offset=i * 4, datatype=PointField.FLOAT32, count=1)
                      for i, name in enumerate(['x', 'y', 'z', 'intensity'])]
        msg.is_bigendian, msg.is_dense = False, True
        msg.point_step, msg.row_step, msg.data = 16, 16 * len(points), xyzi.tobytes()
        return msg

    def read_cloud(self, msg):
        fields = [dict(name=f.name, offset=f.offset, datatype=f.datatype, count=f.count) for f in msg.fields]
        points, counts = decode_cloud(msg.data, fields, msg.width, msg.height, msg.point_step,
                                      msg.row_step, msg.is_bigendian, max_points=self.cfg['max_lidar_points'])
        if not len(points) and counts['input_points']:
            raise ValueError('cloud contains no finite xyz/intensity points')
        return points, counts

    def accept(self, stream, when, details):
        """Commit a stream's stamp to the gate, count it as published and mark its status OK."""
        self.gate.commit(stream, when)
        self.counts[stream + '.published'] += 1
        self.status[stream] = dict(message='published measured input', level=DiagnosticStatus.OK,
                                   stamp_ns=when, **details)
        if stream == 'voxel' and details.get('occupied', 0) + details.get('free', 0) == 0:
            self.status[stream].update(level=DiagnosticStatus.WARN, message='grid is entirely unknown; exported no observed-state points')
        elif details.get('dropped_nonfinite', 0):
            self.status[stream].update(level=DiagnosticStatus.WARN, message='published finite subset; nonfinite returns were dropped')

    def process_one(self, stream, item, when):
        """Decode and transform one message of a stream, then publish it."""
        msg = item[0]
        if stream == 'voxel':
            matrix = self.matrix(msg.header.frame_id, msg.header.stamp)
            occupied, free, counts = decode_voxels(msg.data, (msg.size_x, msg.size_y, msg.size_z),
                [msg.origin.x, msg.origin.y, msg.origin.z],
                [msg.resolutions.x, msg.resolutions.y, msg.resolutions.z],
                max_voxels=self.cfg['max_voxels'], max_output_points=self.cfg['max_output_points'])
            counts.update(source_frame=msg.header.frame_id,
                dimensions=[msg.size_x, msg.size_y, msg.size_z],
                resolutions_m=[msg.resolutions.x, msg.resolutions.y, msg.resolutions.z],
                source_origin=[msg.origin.x, msg.origin.y, msg.origin.z],
                source_z_extent=[msg.origin.z, msg.origin.z + msg.size_z * msg.resolutions.z])
            oc = self.cloud(transform_points(occupied, matrix), msg.header.stamp)
            fc = self.cloud(transform_points(free, matrix), msg.header.stamp)
            self.pub_occupied.publish(oc); self.pub_free.publish(fc)
            self.accept(stream, when, counts)
        elif stream == 'lidar':
            matrix = self.matrix(msg.header.frame_id, msg.header.stamp)
            points, counts = self.read_cloud(msg)
            counts['source_frame'] = msg.header.frame_id
            self.pub_scan.publish(self.cloud(transform_points(points, matrix), msg.header.stamp))
            self.accept(stream, when, counts)
        elif stream == 'pose':
            tf = self.buffer.lookup_transform(self.cfg['target_frame'], self.cfg['base_frame'], Time.from_msg(msg.header.stamp))
            t, q = tf.transform.translation, tf.transform.rotation
            transform_matrix([t.x, t.y, t.z], [q.x, q.y, q.z, q.w])  # validate before publication
            out = Odometry()
            out.header.stamp, out.header.frame_id = msg.header.stamp, self.cfg['target_frame']
            out.child_frame_id = self.cfg['base_frame']
            out.pose.pose.position.x, out.pose.pose.position.y, out.pose.pose.position.z = t.x, t.y, t.z
            norm = np.linalg.norm([q.x, q.y, q.z, q.w])
            out.pose.pose.orientation.x, out.pose.pose.orientation.y = q.x/norm, q.y/norm
            out.pose.pose.orientation.z, out.pose.pose.orientation.w = q.z/norm, q.w/norm
            # TF supplies no covariance/twist estimate. Do not claim precise stationary odometry.
            for i in range(6):
                out.pose.covariance[i*6+i] = out.twist.covariance[i*6+i] = 1e6
            self.pub_pose.publish(out)
            self.accept(stream, when, dict(pose_source='exact_stamp_TF', covariance='unknown', twist='not_estimated'))

    def process_pair(self):
        """Handle the occupied/free pair; waits until both queues have an entry."""
        left, right = self.pending['occupied'], self.pending['free']
        if not left or not right:
            for stream, q in [('occupied', left), ('free', right)]:
                if not q:
                    continue
                try:
                    self.prepare(stream, q[0])
                    self.status[stream].update(level=DiagnosticStatus.WARN, message='waiting for matching occupied/free cloud')
                except ValueError as ex:
                    q.popleft(); self.reject(stream, str(ex))
            return
        try:
            a, b = stamp_ns(left[0][0].header.stamp), stamp_ns(right[0][0].header.stamp)
            if abs(a-b) > round(self.cfg['max_pair_skew_s'] * 1e9):
                old = 'occupied' if a < b else 'free'
                self.pending[old].popleft(); self.reject(old, 'cloud pair timestamp skew exceeds max_pair_skew_s')
                return
            for stream, q in [('occupied', left), ('free', right)]:
                self.prepare(stream, q[0])
            outputs, counts = [], []
            for q in (left, right):
                msg = q[0][0]
                matrix = self.matrix(msg.header.frame_id, msg.header.stamp)
                points, info = self.read_cloud(msg)
                if len(points) > self.cfg['max_output_points']:
                    raise ValueError('cloud pair exceeds max_output_points')
                outputs.append(self.cloud(transform_points(points, matrix), msg.header.stamp)); counts.append(info)
            self.pub_occupied.publish(outputs[0]); self.pub_free.publish(outputs[1])
            for stream, q, when, details in [('occupied', left, a, counts[0]), ('free', right, b, counts[1])]:
                q.popleft(); self.accept(stream, when, details)
        except TransformException as ex:
            if time.monotonic() - min(left[0][1], right[0][1]) >= self.cfg['tf_wait_s']:
                for stream, q in [('occupied', left), ('free', right)]:
                    q.popleft(); self.reject(stream, 'exact-stamp TF unavailable: ' + str(ex))
        except (ValueError, OverflowError, TypeError) as ex:
            for stream, q in [('occupied', left), ('free', right)]:
                q.popleft(); self.reject(stream, str(ex))

    def process_pending(self):
        """Timer: check the clock, then drain the queued messages stream by stream."""
        try:
            self.gate.clock(self.get_clock().now().nanoseconds)
        except ValueError:
            for q in self.pending.values():
                q.clear()
            return
        if self.cfg['input_mode'] == 'cloud_pair':
            self.process_pair()
        for stream, q in self.pending.items():
            if not q or stream in ('occupied', 'free'):
                continue
            item = q[0]
            try:
                when = self.prepare(stream, item)
                self.process_one(stream, item, when)
                q.popleft()
            except TransformException as ex:
                if time.monotonic() - item[1] >= self.cfg['tf_wait_s']:
                    q.popleft(); self.reject(stream, 'exact-stamp TF unavailable: ' + str(ex))
            except (ValueError, OverflowError, TypeError) as ex:
                q.popleft(); self.reject(stream, str(ex))

    def diagnostics(self):
        """Publish one diagnostic status per stream."""
        msg = DiagnosticArray(); msg.header.stamp = self.get_clock().now().to_msg()
        for stream, state in self.status.items():
            status = DiagnosticStatus(); status.name = self.get_fully_qualified_name() + '/' + stream
            status.hardware_id = 'geometry_adapter_' + self.cfg['input_mode']
            status.level, status.message = state['level'], state['message']
            if self.gate.clock_reset:
                status.level, status.message = DiagnosticStatus.ERROR, 'clock reset latched; restart bridge and downstream map session'
            elif state['stamp_ns'] and self.get_clock().now().nanoseconds-state['stamp_ns'] > round(self.cfg['max_message_age_s']*1e9):
                status.level, status.message = DiagnosticStatus.WARN, 'no fresh published input'
            details = dict(state, target_frame=self.cfg['target_frame'], queue_length=len(self.pending[stream]))
            details.update({k: v for k, v in self.counts.items() if k.startswith(stream + '.')})
            status.values = [KeyValue(key=k, value=str(v)) for k, v in details.items()]
            msg.status.append(status)
        self.pub_diagnostics.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = SysnavInputBridge()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()
