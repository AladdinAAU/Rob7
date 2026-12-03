"""Walk one model of the Gazebo world around: the person the robot must follow.

/person/cmd_vel   geometry_msgs/Twist   linear.x forward / linear.y left in the person's own frame, angular.z turn rate
/person/goto      geometry_msgs/PoseStamped   teleport to x, y and heading (the yaw of the pose), world frame
/person/pose      geometry_msgs/PoseStamped   where the person is now (heading = direction the person faces)
The pose is written with Gazebo's set_pose service at `rate` Hz, so the model slides (no walking animation).
With map_png set, the person cannot step into walls or furniture of that occupancy map (black pixels, 0.25 m body radius).
"""
import math

import rclpy
from geometry_msgs.msg import PoseStamped, Twist
from gz.msgs10.boolean_pb2 import Boolean
from gz.msgs10.pose_pb2 import Pose
from gz.transport13 import Node as GzNode
from PIL import Image as PILImage
from rclpy.node import Node


def yaw_of(q) -> float:
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


class PersonMover(Node):
    def __init__(self):
        super().__init__("person_mover")
        defaults = dict(world="aws_hospital", model="person_10", x=0.4168, y=7.4435, yaw=-math.pi / 2, rate=20.0,
                        # the person models face -y when their yaw is 0, so the model yaw is the heading plus 90 degrees
                        yaw_offset=math.pi / 2, map_png="/ws/src/x30_worlds/worlds/aws_hospital/map.png")
        for k, v in defaults.items():
            self.declare_parameter(k, v)
        p = self.get_parameter
        self.x, self.y, self.yaw = p("x").value, p("y").value, p("yaw").value
        self.cmd = Twist()
        self.grid = PILImage.open(p("map_png").value).convert("L") if p("map_png").value else None
        self.gz = GzNode()
        self.service = f"/world/{p('world').value}/set_pose"
        self.pub = self.create_publisher(PoseStamped, "/person/pose", 10)
        self.create_subscription(Twist, "/person/cmd_vel", lambda m: setattr(self, "cmd", m), 10)
        self.create_subscription(PoseStamped, "/person/goto", self.on_goto, 10)
        self.dt = 1.0 / p("rate").value
        self.create_timer(self.dt, self.step)

    def blocked(self, x: float, y: float) -> bool:
        if self.grid is None:
            return False
        w, h = self.grid.size  # map.png: 0.05 m cells, origin (-14.5, -37), row 0 at the top
        return any(self.grid.getpixel((min(max(int((x + dx + 14.5) / 0.05), 0), w - 1), min(max(int(h - (y + dy + 37.0) / 0.05), 0), h - 1))) < 100
                   for dx, dy in ((0, 0), (.25, 0), (-.25, 0), (0, .25), (0, -.25)))

    def on_goto(self, m: PoseStamped) -> None:
        if self.blocked(m.pose.position.x, m.pose.position.y):
            self.get_logger().warning("goto refused: that spot is a wall or furniture")
            return
        self.x, self.y, self.yaw = m.pose.position.x, m.pose.position.y, yaw_of(m.pose.orientation)

    def step(self) -> None:
        c = self.cmd
        nx = self.x + (c.linear.x * math.cos(self.yaw) - c.linear.y * math.sin(self.yaw)) * self.dt
        ny = self.y + (c.linear.x * math.sin(self.yaw) + c.linear.y * math.cos(self.yaw)) * self.dt
        for tx, ty in ((nx, ny), (nx, self.y), (self.x, ny)):  # blocked: slide along the wall, else stay
            if not self.blocked(tx, ty):
                self.x, self.y = tx, ty
                break
        self.yaw = math.atan2(math.sin(self.yaw + c.angular.z * self.dt), math.cos(self.yaw + c.angular.z * self.dt))
        req = Pose()
        req.name = self.get_parameter("model").value
        req.position.x, req.position.y = self.x, self.y
        m = self.yaw + self.get_parameter("yaw_offset").value
        req.orientation.z, req.orientation.w = math.sin(m / 2), math.cos(m / 2)
        self.gz.request(self.service, req, Pose, Boolean, 50)
        out = PoseStamped()
        out.header.stamp = self.get_clock().now().to_msg()
        out.header.frame_id = "map"
        out.pose.position.x, out.pose.position.y = self.x, self.y
        out.pose.orientation.z, out.pose.orientation.w = math.sin(self.yaw / 2), math.cos(self.yaw / 2)
        self.pub.publish(out)


def main():
    rclpy.init()
    rclpy.spin(PersonMover())
