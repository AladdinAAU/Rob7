"""Relay graph topics to a local browser without importing robot/perception code."""

import ipaddress
import json
import math
import threading
import time
import uuid
from http.server import ThreadingHTTPServer
from queue import Empty, Full, Queue
from types import SimpleNamespace

import rclpy
from nav_msgs.msg import OccupancyGrid, Path
from rcl_interfaces.msg import SetParametersResult
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener

from .server import GraphView, encode_grid, handler


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


class ViewerNode(Node):
    """ROS side of the viewer: subscribes to graph state, forwards task requests, returns task decisions."""
    def __init__(self):
        super().__init__("scene_graph_viewer")
        defaults = dict(
            port=8133,
            http_bind_address="127.0.0.1",
            memory_root="",
            state_topic="/scene_graph/state",
            describe_topic="/scene_graph/describe_room",
            result_topic="/scene_graph/semantic_result",
            enrich_topic="/scene_graph/enrich",
            task_topic="/scene_graph/task_instruction",
            task_result_topic="/scene_graph/task_decision",
            task_use_model=False,
            qwen_enabled=False,
            task_timeout_s=300.0,
            task_reasoning_budget_s=15.0,
            task_max_candidates=6,
            map_topic="/map",
            costmap_topic="/global_costmap/costmap",
            path_topic="/plan",
        )
        params = {k: self.declare_parameter(k, v).value for k, v in defaults.items()}
        ipaddress.IPv4Address(params["http_bind_address"])
        if not 1 <= params["task_reasoning_budget_s"] <= 300:
            raise ValueError("task_reasoning_budget_s must be 1..300")
        if not 1 <= params["task_max_candidates"] <= 6:
            raise ValueError("task_max_candidates must be 1..6")
        if not 1 <= params["task_timeout_s"] <= 1800:
            raise ValueError("task_timeout_s must be 1..1800")
        self.requests = Queue(maxsize=4)
        self._task_result_owned = False
        self._client_request_id = None
        self._task_deadline = None
        self.view = GraphView(
            params["memory_root"],
            request_room=self.request_room if params["qwen_enabled"] else None,
            request_enrich=self.request_enrich if params["qwen_enabled"] else None,
            request_task=self.request_task,
        )
        # These explicit viewer parameters must match the graph-node profile.
        # The viewer relays queries; it never creates a model or motion consumer.
        self.view.use_model = bool(params["task_use_model"] and params["qwen_enabled"])
        self.view.task_timeout_s = params["task_timeout_s"]
        self.view.tasks = SimpleNamespace(
            strategy="layered",
            max_model_calls=2,
            reasoning_budget_s=params["task_reasoning_budget_s"],
            max_candidates=params["task_max_candidates"],
        )
        self.view.semantic_result = b"{}"
        latched = QoSProfile(
            depth=1,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE,
        )
        self.create_subscription(String, params["state_topic"], self.on_state, latched)
        self.create_subscription(String, params["result_topic"], self.on_result, 10)
        self.create_subscription(
            String, params["task_result_topic"], self.on_task_result, 10
        )
        self.publisher = self.create_publisher(String, params["describe_topic"], 10)
        self.enrich_publisher = self.create_publisher(
            String, params["enrich_topic"], 10
        )
        self.task_publisher = self.create_publisher(String, params["task_topic"], 10)
        self.create_timer(0.1, self.forward)
        self.live = dict(map=None, costmap=None, path=[], robot=None)
        for key in ("map", "costmap"):
            self.create_subscription(
                OccupancyGrid, params[key + "_topic"], lambda m, key=key: self.on_grid(key, m), latched
            )
        self.create_subscription(Path, params["path_topic"], self.on_path, 10)
        self.tf = Buffer()
        self.tf_listener = TransformListener(self.tf, self)
        self.create_timer(0.5, self.publish_live)
        self.add_on_set_parameters_callback(
            lambda _: SetParametersResult(
                successful=False, reason="Restart viewer to change configuration"
            )
        )
        self.server = ThreadingHTTPServer(
            (params["http_bind_address"], params["port"]), handler(self.view)
        )
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.get_logger().info(f"Viewer at http://127.0.0.1:{self.server.server_port}")

    def on_grid(self, key, msg):
        info = msg.info
        pose = info.origin
        try:
            grid = encode_grid(msg.data, info.width, info.height, info.resolution,
                               (pose.position.x, pose.position.y, yaw_of(pose.orientation)))
        except ValueError as exc:
            self.get_logger().warning(f"{key}: {exc}")
            return
        self.live[key] = grid | dict(stamp=f"{msg.header.stamp.sec}.{msg.header.stamp.nanosec}")

    def on_path(self, msg):
        poses = list(msg.poses[::5]) + list(msg.poses[-1:])
        self.live["path"] = [[round(p.pose.position.x, 2), round(p.pose.position.y, 2)] for p in poses]

    def publish_live(self):
        try:
            t = self.tf.lookup_transform("map", "base_link", rclpy.time.Time()).transform
            self.live["robot"] = [t.translation.x, t.translation.y, yaw_of(t.rotation)]
        except TransformException:
            pass  # no localisation yet
        data = json.dumps(self.live).encode()
        with self.view.lock:
            self.view.live = data

    def request_room(self, room):
        try:
            self.requests.put_nowait(("room", room))
        except Full:
            raise ValueError("Viewer request queue full")

    def request_enrich(self, value):
        try:
            self.requests.put_nowait(("enrich", value))
        except Full:
            raise ValueError("Viewer request queue full")

    def on_state(self, msg):
        try:
            self.view.update(msg.data)
        except ValueError as exc:
            self.get_logger().warning(str(exc))

    def on_result(self, msg):
        with self.view.lock:
            self.view.semantic_result = msg.data.encode()
            if not self._task_result_owned:
                self.view.result = self.view.semantic_result

    def request_task(self, instruction):
        """Queue one task instruction; only one query may be pending at a time."""
        with self.view.lock:
            if self._client_request_id is not None:
                raise ValueError("A task query is already pending")
            client_request_id = uuid.uuid4().hex
            envelope = json.dumps(
                dict(instruction=instruction, client_request_id=client_request_id)
            )
            try:
                self.requests.put_nowait(("task", envelope))
            except Full:
                raise ValueError("Viewer request queue full")
            self._task_result_owned = True
            self._client_request_id = client_request_id
            self._task_deadline = (
                time.monotonic() + self.view.tasks.reasoning_budget_s + 2.0
            )
            self.view.result = b'{"status":"running","operation":"task","dry_run":true}'

    def on_task_result(self, msg):
        """Accept a task decision object from the scene graph and hand it to the view."""
        try:
            value = json.loads(msg.data)
            if not isinstance(value, dict) or not value:
                raise ValueError("Expected a task decision object")
        except (ValueError, TypeError) as exc:
            self.get_logger().warning(str(exc))
            return
        with self.view.lock:
            if (
                self._client_request_id is None
                or value.get("client_request_id") != self._client_request_id
            ):
                return
            self._task_result_owned = True
            pending = value.get("status") in ("submitted", "running")
            self.view.result = (
                b'{"status":"running","operation":"task","dry_run":true}'
                if pending
                else msg.data.encode()
            )
            if not pending:
                self._client_request_id = None
                self._task_deadline = None

    def expire_task(self):
        """Drop the pending task query once its deadline passes."""
        with self.view.lock:
            if self._task_deadline is None or time.monotonic() < self._task_deadline:
                return
            expired = self._client_request_id
            self._client_request_id = None
            self._task_deadline = None
            self.view.result = json.dumps(
                dict(
                    outcome="need_clarification",
                    candidate_id=None,
                    search_candidate_id=None,
                    target_position=None,
                    dry_run=True,
                    source="viewer_timeout",
                    client_request_id=expired,
                    reply="The live graph did not answer in time. Is mapping still running?",
                )
            ).encode()

    def forward(self):
        """Timer: expire stale queries, then publish the next queued request."""
        self.expire_task()
        try:
            kind, value = self.requests.get_nowait()
            if kind == "task":
                with self.view.lock:
                    if (
                        json.loads(value)["client_request_id"]
                        != self._client_request_id
                    ):
                        return
            publisher = (
                self.task_publisher
                if kind == "task"
                else self.enrich_publisher if kind == "enrich" else self.publisher
            )
            publisher.publish(String(data=value))
        except Empty:
            pass

    def destroy_node(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=1)
        return super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = ViewerNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
