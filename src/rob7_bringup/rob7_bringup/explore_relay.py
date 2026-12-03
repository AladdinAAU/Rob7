"""Send TARE's /way_point to /robot/goals, but only when it is time for a new goal.

Every /robot/goals message replaces the queue and cancels the active Nav2 goal (x30_task_executor), and TARE republishes its
lookahead waypoint continuously, so relaying each one would keep cancelling the robot. A goal is sent when none was sent yet,
the robot is within reach_m of the last one, the waypoint jumped more than jump_m from it, or timeout_s has passed.
"""
import math

import rclpy
from geometry_msgs.msg import PointStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Bool

from rob7_msgs.msg import CustomGoal, GoalArray


class ExploreRelay(Node):
    def __init__(self):
        super().__init__('explore_relay')
        for name, value in (('reach_m', 0.6), ('jump_m', 3.0), ('timeout_s', 20.0)):
            self.declare_parameter(name, value)
        self.pub = self.create_publisher(GoalArray, '/robot/goals', 10)
        self.create_subscription(PointStamped, '/way_point', self.on_waypoint, 10)
        self.create_subscription(Odometry, '/sysnav_inputs/state_estimation', self.on_odom, 10)
        self.robot = None
        self.sent = None  # (x, y, time) of the last goal sent
        # TARE gives up within seconds if it starts before the robot walks (legged: ~30 s to stand), so it starts on /x30/ready
        self.ready = False
        self.start_pub = self.create_publisher(Bool, '/start_exploration', 1)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(Bool, '/x30/ready', self.on_ready, latched)
        self.waypoints_seen = False
        self.create_timer(2.0, self.start)

    def on_ready(self, msg: Bool) -> None:
        self.ready = bool(msg.data)

    def start(self) -> None:
        if self.ready and not self.waypoints_seen:  # repeated until TARE answers: it may still be starting
            self.start_pub.publish(Bool(data=True))

    def on_odom(self, odom: Odometry) -> None:
        self.robot = (odom.pose.pose.position.x, odom.pose.pose.position.y)

    def due(self, x: float, y: float, now: float) -> bool:
        if self.sent is None:
            return True
        sx, sy, t = self.sent
        p = self.get_parameter
        reached = self.robot is not None and math.dist(self.robot, (sx, sy)) < p('reach_m').value
        return reached or math.dist((x, y), (sx, sy)) > p('jump_m').value or now - t > p('timeout_s').value

    def on_waypoint(self, point: PointStamped) -> None:
        x, y = point.point.x, point.point.y
        if math.isfinite(x) and math.isfinite(y):
            self.waypoints_seen = True
        if self.robot is None or not (math.isfinite(x) and math.isfinite(y)):  # TARE's first waypoint is NaN when it ticks before odometry
            return
        now = self.get_clock().now().nanoseconds * 1e-9
        if not self.due(x, y, now):
            return
        yaw = math.atan2(y - self.robot[1], x - self.robot[0])
        goal = CustomGoal(goalid='explore', wait_time=0)
        goal.goal.header = point.header
        goal.goal.pose.position = point.point
        goal.goal.pose.orientation.z, goal.goal.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        self.pub.publish(GoalArray(header=point.header, goals=[goal]))
        self.sent = (x, y, now)


def main():
    rclpy.init()
    rclpy.spin(ExploreRelay())
