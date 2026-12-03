"""Real robot: record the robot's current /odom position as a named place (or remove one) in the places file."""
import os
from pathlib import Path

import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rob7_msgs.msg import CustomTeach
from robot_task_handler import places


class Teach(Node):
    def __init__(self):
        super().__init__('teach')
        default = Path(os.environ.get('ROB7_CONFIGS', '/rob7/configs')) / 'qwen' / 'map_lab.json'
        self.declare_parameter('map_file', str(default))
        self.position = None
        self.create_subscription(Odometry, '/odom', self.on_odom, 10)
        self.create_subscription(CustomTeach, '/robot/teach', self.on_teach, 10)

    def on_odom(self, msg):
        self.position = (msg.pose.pose.position.x, msg.pose.pose.position.y)

    def on_teach(self, msg):
        map_file = self.get_parameter('map_file').value
        try:
            if msg.action == CustomTeach.TEACH:
                if self.position is None:
                    raise ValueError('no /odom received yet')
                places.add_place(map_file, msg.place_id, msg.description, *self.position)
                self.get_logger().info(f'Taught {msg.place_id} at {self.position}')
            elif msg.action == CustomTeach.REMOVE:
                self.get_logger().info(f'Removed {places.remove_place(map_file, msg.place_id)} place(s) named {msg.place_id}')
        except (OSError, ValueError) as exc:
            self.get_logger().error(f'Teach failed: {exc}')


def main(args=None):
    rclpy.init(args=args)
    node = Teach()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
