"""Instruction-driven graph retrieval -> validated approach -> Nav2 -> observation request.
Launching this node does not enable motion. enable_motion must be set explicitly.
"""

import copy
import json
import math
from concurrent.futures import ThreadPoolExecutor, Future
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import OccupancyGrid
from nav2_msgs.action import ComputePathToPose, NavigateToPose
from std_msgs.msg import String
from .navigation import approach_pose
from .task_reasoning import (
    current_object,
    matches_target,
    fresh_object_observation,
    query,
    current_relation,
    TaskReasoner,
)


def checked(callback):
    """Wrap a future callback so an exception frees the navigator instead of leaving it stuck busy."""
    def run(self, future):
        try:
            return callback(self, future)
        except Exception as exc:
            self.busy = False
            self.report(status="rejected", error=str(exc))

    return run


class Navigator(Node):
    """Optional motion node: instruction, then task decision, then Nav2 path and goal; moves only with enable_motion."""
    def __init__(self):
        super().__init__("scene_graph_navigator")

        def param(k, v):
            return self.declare_parameter(k, v).value

        self.enabled = param("enable_motion", False)
        self.use_model = param("use_model", True)
        directory = param("output_dir", "")
        if not directory:
            raise ValueError("navigator requires its own output_dir")
        self.reasoner = TaskReasoner(
            directory,
            param("memory_root", ""),
            base_url=param("qwen_base_url", ""),
            endpoint_file=param("qwen_endpoint_file", ""),
            model=param("qwen_model", "qwen3-vl"),
            timeout_s=param("task_timeout_s", 60.0),
            reasoning_budget_s=param("task_reasoning_budget_s", 15.0),
            max_tokens=384,
        )
        self.clearance = param("robot_clearance_m", 0.4)
        self.stand_off = param("stand_off_m", 1.0)
        self.refinement_tolerance = param("target_refinement_tolerance_m", 0.2)
        if not 0 <= self.refinement_tolerance <= 1.0:
            raise ValueError("target refinement tolerance must be 0..1 metres")
        self.max_map_age = param("max_map_age_s", 5.0)
        self.verification_wait = param("verification_wait_s", 60.0)
        self.state = None
        self.map = None
        self.map_received = 0
        self.future = None
        self.active = None
        self.goal_handle = None
        self.busy = False
        self.cancelled = False
        self.phase = "idle"
        self.awaiting = None
        self.search_remaining = []
        self.pool = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="navigation-reasoner"
        )
        qos = QoSProfile(
            depth=1,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE,
        )
        self.create_subscription(
            String, param("state_topic", "/scene_graph/state"), self.on_state, qos
        )
        self.create_subscription(
            OccupancyGrid, param("map_topic", "/remap/map"), self.on_map, qos
        )
        self.create_subscription(
            String,
            param("instruction_topic", "/scene_graph/navigate_instruction"),
            self.on_instruction,
            10,
        )
        self.create_subscription(
            String, "/scene_graph/navigation_cancel", self.cancel, 10
        )
        self.results = self.create_publisher(
            String, "/scene_graph/navigation_result", 10
        )
        self.path = ActionClient(self, ComputePathToPose, "compute_path_to_pose")
        self.nav = ActionClient(self, NavigateToPose, "navigate_to_pose")
        self.create_timer(0.1, self.tick)

    def report(self, **value):
        self.results.publish(String(data=json.dumps(value)))

    def on_state(self, msg):
        """Store the latest graph state (schema v3 only)."""
        try:
            value = json.loads(msg.data)
            if value.get("schema_version") != 3:
                raise ValueError("expected graph v3")
            self.state = value
            self.verify_arrival()
        except (ValueError, KeyError) as exc:
            self.report(status="rejected", error=str(exc))

    def on_map(self, msg):
        if msg.header.frame_id == "map":
            self.map = msg
            self.map_received = self.get_clock().now().nanoseconds

    def on_instruction(self, msg):
        """Start reasoning on an instruction; rejected while busy or without a graph."""
        if self.busy or not self.state:
            self.report(status="rejected", error="busy or graph unavailable")
            return
        self.busy = True
        self.phase = "reasoning"
        self.active = None
        self.awaiting = None
        self.goal_handle = None
        self.instruction = msg.data
        self.cancelled = False
        snapshot = copy.deepcopy(self.state)

        def reason():
            intent, _ = (
                self.reasoner.interpret_instruction(snapshot, msg.data)
                if self.use_model
                else (None, None)
            )
            self.reasoner.submit(
                snapshot, msg.data, use_model=self.use_model, intent_override=intent
            )
            return self.reasoner.finish(copy.deepcopy(self.state))

        self.future = self.pool.submit(reason)
        self.report(status="reasoning")

    def valid_target(self):
        if self.cancelled or not self.active or not self.state:
            return False
        if self.state["binding"] != self.active["binding"]:
            return False
        oid = self.active.get("candidate_id")
        if oid is None:
            if self.active.get("search_object_id") is not None:  # remembered object to go and re-inspect
                return str(self.active["search_object_id"]) in self.state["objects"]
            return (
                self.active.get("search_region_id") in self.state["regions"]
                and self.state["regions"][self.active["search_region_id"]].get("status")
                != "retired"
            )
        obj = self.state["objects"].get(str(oid))
        if (
            not obj
            or not current_object(self.state, obj)
            or not matches_target(obj, self.active["intent"], include_detector=False)
        ):
            return False
        if obj.get("region_id") != self.active.get(
            "target_region_id", obj.get("region_id")
        ):
            return False
        if self.active.get("intent", {}).get("predicate") and not any(
            current_relation(self.state, self.state["edges"][eid])
            for eid in self.active.get("relationship_ids", [])
            if eid in self.state["edges"]
        ):
            return False
        # Small refinements of a stationary landmark do not change its use/identity.
        # Compare against the original planned position, so drift cannot accumulate.
        return (
            math.dist(obj["position"][:2], self.active["target_position"][:2])
            <= self.refinement_tolerance
        )

    def verify_arrival(self):
        if self.awaiting is None or not self.state or not self.active:
            return
        if self.state["binding"] != self.active["binding"]:
            self.cancel(None)
            return
        intent = self.active.get("intent")
        if not intent:
            return
        oid = self.active.get("candidate_id")
        for obj in self.state["objects"].values():
            if oid is not None and obj["id"] != oid:
                continue
            if not matches_target(
                obj, intent, include_detector=False
            ) or not current_object(self.state, obj):
                continue
            fresh = fresh_object_observation(self.state, obj, self.awaiting)
            if fresh:
                self.awaiting = None
                if oid is not None:
                    self.report(status="target_visually_confirmed", candidate_id=oid)
                else:
                    self.report(status="search_found_candidate", candidate_id=obj["id"])
                    self.on_instruction(String(data=self.instruction))
                return

    def tick(self):
        """Periodic timer; ends the arrival-verification wait after verification_wait seconds."""
        if (
            self.awaiting is not None
            and self.get_clock().now().nanoseconds - self.awaiting
            > self.verification_wait * 1e9
        ):
            self.awaiting = None
            if self.search_remaining:
                decision = copy.deepcopy(self.active)
                decision["search_regions"] = self.search_remaining
                self.future = Future()
                self.future.set_result(decision)
                self.busy = True
            else:
                self.report(
                    status="needs_observation",
                    reason="No fresh confirming object evidence after arrival",
                )

        if self.busy and self.phase == "navigating" and not self.valid_target():
            self.cancel(None)
        if self.future is None or not self.future.done():
            return
        future, self.future = self.future, None
        try:
            decision = future.result()
            if self.cancelled:
                self.busy = False
                return
            if decision.get("status") == "rejected":
                raise ValueError(decision["error"])
            self.active = decision
            if decision.get("candidate_id") is not None:
                latest, _ = query(
                    self.state, self.instruction, intent_override=decision["intent"]
                )
                if latest["baseline"]["candidate_id"] != decision["candidate_id"]:
                    raise ValueError("target no longer satisfies the instruction")
                obj = self.state["objects"][str(decision["candidate_id"])]
                decision.update(
                    target_position=copy.deepcopy(obj["position"]),
                    target_geometry_revision=obj["geometry_revision"],
                    target_region_id=obj.get("region_id"),
                )
            target = decision.get("target_position")
            if target is None and decision.get("search_regions"):
                region = decision["search_regions"][0]
                self.search_remaining = decision["search_regions"][1:]
                target = region["centroid_map_xy"]
                self.active["search_region_id"] = region["id"]
            sid = decision.get("search_candidate_id")
            if target is None and sid is not None and str(sid) in self.state["objects"]:
                # the reasoner remembers this object but has no current sighting: drive there, then verify on arrival
                target = self.state["objects"][str(sid)]["position"]
                self.active["search_object_id"] = sid
            if target is None:
                self.report(status="no_navigation_target", decision=decision)
                self.busy = False
                return
            if self.enabled and self.state.get("mode") != "online":
                raise ValueError("motion requires a live online graph")
            if not self.valid_target():
                raise ValueError("target changed before navigation")
            if (
                self.map is None
                or self.get_clock().now().nanoseconds - self.map_received
                > self.max_map_age * 1e9
            ):
                raise ValueError("fresh occupancy map required")
            m = self.map
            q = m.info.origin.orientation
            if abs(q.x) + abs(q.y) > 1e-6:
                raise ValueError("tilted occupancy map unsupported")
            pose = approach_pose(
                target,
                np.asarray(m.data).reshape(m.info.height, m.info.width),
                m.info.resolution,
                [
                    m.info.origin.position.x,
                    m.info.origin.position.y,
                    math.atan2(2 * q.w * q.z, 1 - 2 * q.z * q.z),
                ],
                stand_off=self.stand_off,
                clearance=self.clearance,
                max_stand_off=3.5 if self.active.get("search_object_id") is not None else None,
            )
            self.goal = PoseStamped()
            self.goal.header.frame_id = "map"
            self.goal.header.stamp = self.get_clock().now().to_msg()
            self.goal.pose.position.x = pose["x"]
            self.goal.pose.position.y = pose["y"]
            self.goal.pose.orientation.z = math.sin(pose["yaw"] / 2)
            self.goal.pose.orientation.w = math.cos(pose["yaw"] / 2)
            if not self.enabled:
                self.report(
                    status="approach_planned_motion_disabled",
                    approach=pose,
                    decision=decision,
                )
                self.busy = False
                return
            if not self.path.server_is_ready() or not self.nav.server_is_ready():
                raise ValueError("Nav2 planner/navigator unavailable")
            self.phase = "planning"
            self.path.send_goal_async(
                ComputePathToPose.Goal(goal=self.goal)
            ).add_done_callback(self.path_accepted)
        except Exception as exc:
            self.busy = False
            self.report(status="rejected", error=str(exc))

    @checked
    def path_accepted(self, future):
        handle = future.result()
        if not handle.accepted:
            self.busy = False
            self.report(status="path_rejected")
            return
        self.goal_handle = handle
        handle.get_result_async().add_done_callback(self.path_finished)

    @checked
    def path_finished(self, future):
        """Callback for the path query: stop unless it succeeded with a non-empty path."""
        result = future.result()
        if (
            result.status != 4
            or not result.result.path.poses
            or not self.valid_target()
        ):
            self.busy = False
            self.report(
                status=(
                    "cancelled"
                    if self.cancelled
                    else "no_reachable_path_or_target_changed"
                )
            )
            return
        self.nav.send_goal_async(NavigateToPose.Goal(pose=self.goal)).add_done_callback(
            self.nav_accepted
        )

    @checked
    def nav_accepted(self, future):
        """Callback for the Nav2 goal response; reports when the goal is rejected."""
        self.goal_handle = future.result()
        if not self.goal_handle.accepted:
            self.busy = False
            self.report(status="navigation_rejected")
            return
        self.goal_handle.get_result_async().add_done_callback(self.arrived)
        if self.cancelled:
            self.phase = "cancelling"
            self.goal_handle.cancel_goal_async()
            return
        self.phase = "navigating"
        self.report(status="navigating", candidate_id=self.active.get("candidate_id"))

    @checked
    def arrived(self, future):
        """Callback for the Nav2 goal result; frees the navigator."""
        result = future.result()
        self.busy = False
        if self.cancelled:
            self.phase = "idle"
            self.awaiting = None
            self.report(
                status="cancelled", candidate_id=(self.active or {}).get("candidate_id")
            )
            return
        self.phase = "awaiting_verification"
        self.awaiting = (
            self.get_clock().now().nanoseconds if result.status == 4 else None
        )
        self.report(
            status=(
                "arrived_needs_visual_confirmation"
                if result.status == 4
                else "navigation_failed"
            ),
            candidate_id=self.active.get("candidate_id"),
            search_region_id=self.active.get("search_region_id"),
        )

    def cancel(self, msg):
        self.cancelled = True
        self.awaiting = None
        self.search_remaining = []
        self.phase = "cancelling"
        if self.goal_handle is not None:
            self.goal_handle.cancel_goal_async()
        self.report(status="cancel_requested")

    def destroy_node(self):
        self.pool.shutdown(wait=True, cancel_futures=True)
        self.reasoner.close()
        return super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = Navigator()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
