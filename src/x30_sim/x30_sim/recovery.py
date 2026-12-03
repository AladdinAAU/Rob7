"""Manual simulation-only recovery; preserves world time and odometry origin."""
from collections import deque
import argparse
import json
import math
from pathlib import Path
import subprocess
import threading
import time


def pose_values(message):
    p, q = message.position, message.orientation
    values = (p.x, p.y, p.z, q.x, q.y, q.z, q.w)
    if not all(math.isfinite(v) for v in values):
        raise ValueError('nonfinite pose')
    norm = math.sqrt(sum(v*v for v in values[3:]))
    if norm < 1e-6:
        raise ValueError('invalid orientation')
    x, y, z, w = (v/norm for v in values[3:])
    return dict(x=p.x, y=p.y, z=p.z,
                yaw=math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z)), up_z=1-2*(x*x+y*y))


def upright(pose, height):
    """height=None checks the tilt only (legged: the body height swings while walking)."""
    return (pose['up_z'] >= math.cos(math.radians(8))
            and (height is None or abs(pose['z']-height) < .10))


def recovery_target(history, now, fallback, retreat_s=2.):
    eligible = [pose for stamp, pose in history if stamp <= now-retreat_s]
    return dict(eligible[-1] if eligible else fallback)


def main():
    import rclpy
    from rclpy.node import Node
    from rclpy.parameter import Parameter
    from rclpy.callback_groups import ReentrantCallbackGroup
    from rclpy.executors import MultiThreadedExecutor, ExternalShutdownException
    from rclpy.qos import qos_profile_sensor_data
    from nav_msgs.msg import Odometry
    from geometry_msgs.msg import Twist
    from std_msgs.msg import Bool
    from std_srvs.srv import Trigger
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--world', required=True)
    parser.add_argument('--model', default='x30')
    parser.add_argument('--spawn-x', type=float, required=True)
    parser.add_argument('--spawn-y', type=float, required=True)
    parser.add_argument('--spawn-yaw', type=float, default=0.)
    parser.add_argument('--height', type=float, required=True)
    parser.add_argument('--log-file', default='')
    parser.add_argument('--legged', action='store_true', help='hold the stand-up state machine while the robot is put back')
    args = parser.parse_args()
    level = None if args.legged else args.height  # height used to judge "upright"
    if not all(math.isfinite(v) for v in (args.spawn_x, args.spawn_y, args.spawn_yaw, args.height)):
        raise ValueError('invalid recovery spawn')

    class Recovery(Node):
        def __init__(self):
            super().__init__('kinematic_recovery', parameter_overrides=[Parameter('use_sim_time', value=True)])
            self.cb = ReentrantCallbackGroup()
            self.history = deque(maxlen=120)
            self.latest = None
            self.busy = threading.Lock()
            self.active = False
            self.fallback = dict(x=args.spawn_x, y=args.spawn_y, z=args.height, yaw=args.spawn_yaw, up_z=1.)
            self.velocity = self.create_publisher(Twist, '/cmd_vel', 10)
            self.estop = self.create_publisher(Bool, '/x30/estop', 10)
            self.hold = self.create_publisher(Bool, '/sim/legged/hold', 10)
            self.create_subscription(Odometry, '/gt/odom_raw', self.odom, qos_profile_sensor_data, callback_group=self.cb)
            self.create_service(Trigger, '/sim/recover_upright', self.recover, callback_group=self.cb)
            self.get_logger().info('Manual upright recovery ready; map/clock origins will not be reset')

        def odom(self, msg):
            try:
                pose = pose_values(msg.pose.pose)
            except ValueError:
                return
            stamp = msg.header.stamp.sec + msg.header.stamp.nanosec*1e-9
            self.latest = (stamp, pose)
            if (not self.active and upright(pose, level)
                    and (not self.history or stamp-self.history[-1][0] >= .5)):
                self.history.append((stamp, pose))

        def stop_motion(self):
            self.estop.publish(Bool(data=True))
            self.velocity.publish(Twist())

        def recover(self, request, response):
            if not self.busy.acquire(blocking=False):
                response.success, response.message = False, 'Recovery already in progress'
                return response
            self.active = True
            record = dict(start_ns=self.get_clock().now().nanoseconds, success=False,
                          map_origin_reset=False, simulation_clock_reset=False)
            try:
                if self.latest is None:
                    raise RuntimeError('No simulator pose received yet')
                now = self.latest[0]
                target = recovery_target(tuple(self.history), now, self.fallback)
                target['z'] = args.height
                record['target'] = target
                if args.legged:
                    self.hold.publish(Bool(data=True))  # the bridge keeps the robot in the standing state while it is moved
                # Stop before moving, and keep blocking commands while the pose settles.
                for _ in range(5):
                    self.stop_motion()
                    time.sleep(.05)
                qz, qw = math.sin(target['yaw']/2), math.cos(target['yaw']/2)
                req = (f'name: {json.dumps(args.model)} position {{x: {target["x"]} y: {target["y"]} z: {target["z"]}}} '
                       f'orientation {{x: 0 y: 0 z: {qz} w: {qw}}}')
                command = ['gz', 'service', '-s', f'/world/{args.world}/set_pose',
                           '--reqtype', 'gz.msgs.Pose', '--reptype', 'gz.msgs.Boolean',
                           '--timeout', '4000', '--req', req]
                reply = subprocess.run(command, capture_output=True, text=True, timeout=7)
                if reply.returncode != 0 or 'data: true' not in reply.stdout:
                    raise RuntimeError('Gazebo rejected recovery pose')
                deadline = time.monotonic()+5
                confirmed_since = None
                while time.monotonic() < deadline:
                    self.stop_motion()
                    stamp, pose = self.latest
                    if (stamp > now and upright(pose, level)
                            and math.hypot(pose['x']-target['x'], pose['y']-target['y']) < .15):
                        if confirmed_since is None:
                            confirmed_since = time.monotonic()
                        if time.monotonic()-confirmed_since >= .5:
                            record['success'] = True
                            break
                    else:
                        confirmed_since = None
                    time.sleep(.05)
                if not record['success']:
                    raise RuntimeError('Could not confirm upright pose; movement remains stopped')
                # Discard recent approach-to-collision checkpoints after backing away.
                self.history.clear()
                self.velocity.publish(Twist())
                self.estop.publish(Bool(data=False))
                response.success = True
                response.message = 'Recovered upright at a previous checkpoint; map preserved'
            except Exception as error:
                self.stop_motion()
                record['error'] = str(error)
                response.success, response.message = False, str(error)
            finally:
                if args.legged:
                    self.hold.publish(Bool(data=False))  # let it walk again (from the standing state, or from passive after a fall)
                record['end_ns'] = self.get_clock().now().nanoseconds
                if args.log_file:
                    try:
                        with Path(args.log_file).open('a') as stream:
                            stream.write(json.dumps(record)+'\n')
                            stream.flush()
                    except OSError as error:
                        self.get_logger().error(f'Recovery log could not be saved: {error}')
                self.active = False
                self.busy.release()
            return response

    rclpy.init()
    node = Recovery()
    executor = MultiThreadedExecutor(num_threads=3)
    executor.add_node(node)
    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        executor.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
