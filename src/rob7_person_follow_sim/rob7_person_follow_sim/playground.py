"""Web page to play with the person-following robot: http://localhost:8088

Left: the robot's camera. Right: top-down hospital map with the robot,
the person, Qwen's waypoint and the goal sent to Nav2. Keyboard drives the person (W/S forward/back, A/D sidestep,
Q/E turn, Shift = run); clicking the map teleports the person. Everything the page shows comes from topics, nothing is faked.
"""
import io
import json
import math
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import rclpy
from geometry_msgs.msg import PoseStamped, Twist
from PIL import Image as PILImage
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import Image
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener

from rob7_msgs.msg import GoalArray

HTML = (Path(__file__).parent / "playground.html").read_text(encoding="utf-8") if (Path(__file__).parent / "playground.html").exists() else ""


class Playground(Node):
    def __init__(self):
        super().__init__("playground")
        for k, v in dict(port=8088, map_png="/ws/src/x30_worlds/worlds/aws_hospital/map.png", person_speed=0.4).items():
            self.declare_parameter(k, v)
        self.cmd_pub = self.create_publisher(Twist, "/person/cmd_vel", 10)
        self.goto_pub = self.create_publisher(PoseStamped, "/person/goto", 10)
        self.jpeg = b""
        self.person = self.qwen = self.goal = None
        self.last_cmd = 0.0
        self.calls = []
        self.tf = Buffer()
        TransformListener(self.tf, self)
        self.create_subscription(Image, "/camera/color/image_raw", self.on_image, 1)
        self.create_subscription(PoseStamped, "/person/pose", lambda m: setattr(self, "person", m.pose), 10)
        self.create_subscription(String, "/person_follow/log", self.on_log, 10)
        self.create_subscription(GoalArray, "/robot/goals", self.on_goal, 10)
        self.create_timer(0.1, self.deadman)
        threading.Thread(target=self.serve, daemon=True).start()

    def on_image(self, m) -> None:
        if time.time() - getattr(self, "t_img", 0) < 0.2:
            return
        self.t_img = time.time()
        buf = io.BytesIO()
        PILImage.frombytes("RGB", (m.width, m.height), bytes(m.data)).save(buf, "JPEG", quality=80)
        self.jpeg = buf.getvalue()

    def on_log(self, m) -> None:
        self.qwen = json.loads(m.data)
        self.qwen["wall"] = time.time()
        self.calls.append(self.qwen["wall"])
        self.calls = self.calls[-20:]

    def on_goal(self, m) -> None:
        g = m.goals[0].goal.pose
        self.goal = dict(x=g.position.x, y=g.position.y, wall=time.time())

    def deadman(self) -> None:  # the person stops when the page stops sending keys
        if self.last_cmd and time.time() - self.last_cmd > 0.35:
            self.cmd_pub.publish(Twist())
            self.last_cmd = 0.0

    def robot(self):
        try:
            t = self.tf.lookup_transform("map", "base_link", Time()).transform
        except TransformException:
            return None
        q = t.rotation
        return [t.translation.x, t.translation.y, math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))]

    def state(self) -> dict:
        p = self.person
        yaw = math.atan2(2 * p.orientation.w * p.orientation.z, 1 - 2 * p.orientation.z ** 2) if p else 0
        q = self.qwen
        age = time.time() - q["wall"] if q else None
        status = "waiting for Qwen"
        if q:
            status = "FOLLOWING" if q["visible"] else "SEARCHING (target not visible)"
        return dict(robot=self.robot(), person=[p.position.x, p.position.y, yaw] if p else None, qwen=q, qwen_age=age, status=status,
                    goal=self.goal, rate=(len(self.calls) - 1) / (self.calls[-1] - self.calls[0]) if len(self.calls) > 2 else 0)

    def serve(self) -> None:
        node = self
        map_png = Path(self.get_parameter("map_png").value).read_bytes()

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def send(self, body, ctype):
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path == "/state":
                    self.send(json.dumps(node.state()).encode(), "application/json")
                elif self.path.startswith("/frame.jpg"):
                    self.send(node.jpeg, "image/jpeg")
                elif self.path == "/map.png":
                    self.send(map_png, "image/png")
                else:
                    self.send(HTML.encode(), "text/html; charset=utf-8")

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                if self.path == "/cmd":  # body-frame velocity of the person
                    s = node.get_parameter("person_speed").value * (2 if body.get("run") else 1)
                    t = Twist()
                    t.linear.x, t.linear.y, t.angular.z = body["fwd"] * s, body["left"] * s, body["turn"] * 1.2
                    node.cmd_pub.publish(t)
                    node.last_cmd = time.time() if any(body[k] for k in ("fwd", "left", "turn")) else 0.0
                elif self.path == "/goto":
                    m = PoseStamped()
                    m.pose.position.x, m.pose.position.y = body["x"], body["y"]
                    yaw = body.get("yaw", node.state()["person"][2] if node.person else 0)
                    m.pose.orientation.z, m.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
                    node.goto_pub.publish(m)
                self.send(b"{}", "application/json")

        ThreadingHTTPServer(("0.0.0.0", int(self.get_parameter("port").value)), H).serve_forever()


def main():
    rclpy.init()
    rclpy.spin(Playground())
