"""Local fake Nav2 servers: exercise the adapter without connecting to a robot."""

import json
import copy
import time
from pathlib import Path
import pytest

rclpy = pytest.importorskip("rclpy")
from rclpy.node import Node
from rclpy.executors import SingleThreadedExecutor
from rclpy.action import ActionServer
from nav_msgs.msg import OccupancyGrid
from nav2_msgs.action import ComputePathToPose, NavigateToPose
from std_msgs.msg import String
from rob7_scene_graph.navigator import Navigator


def test_instruction_to_path_to_navigation_requests_verification(tmp_path):
    rclpy.init(
        args=[
            "--ros-args",
            "-p",
            f"output_dir:={tmp_path}",
            "-p",
            "use_model:=false",
            "-p",
            "enable_motion:=true",
        ]
    )
    node = Navigator()
    probe = Node("fake_nav2")
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    executor.add_node(probe)
    calls = []

    def plan(handle):
        calls.append("plan")
        result = ComputePathToPose.Result()
        result.path.poses = [handle.request.goal]
        handle.succeed()
        return result

    def navigate(handle):
        calls.append("navigate")
        handle.succeed()
        return NavigateToPose.Result()

    planner = ActionServer(probe, ComputePathToPose, "compute_path_to_pose", plan)
    navigator = ActionServer(probe, NavigateToPose, "navigate_to_pose", navigate)
    reports = []
    probe.create_subscription(
        String,
        "/scene_graph/navigation_result",
        lambda m: reports.append(json.loads(m.data)),
        10,
    )
    state = json.loads(
        (Path(__file__).parent / "fixtures/task_graph.json").read_bytes()
    )
    state["mode"] = "online"
    node.on_state(String(data=json.dumps(state)))
    m = OccupancyGrid()
    m.header.frame_id = "map"
    m.info.width = 200
    m.info.height = 200
    m.info.resolution = 0.1
    m.info.origin.position.x = -10.0
    m.info.origin.position.y = -10.0
    m.info.origin.orientation.w = 1.0
    m.data = [0] * 40000
    node.on_map(m)
    try:
        deadline = time.monotonic() + 5
        while (
            not node.path.server_is_ready() or not node.nav.server_is_ready()
        ) and time.monotonic() < deadline:
            executor.spin_once(timeout_sec=0.05)
        node.on_instruction(String(data="Find the table"))
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline and not any(
            r.get("status") == "arrived_needs_visual_confirmation" for r in reports
        ):
            executor.spin_once(timeout_sec=0.05)
        assert calls == ["plan", "navigate"], reports
        assert any(
            r.get("status") == "arrived_needs_visual_confirmation" for r in reports
        )
        assert not any(r.get("status") == "grabbed" for r in reports)
        # A new acquisition grounds the target after arrival; arrival alone is not confirmation.
        fresh = copy.deepcopy(
            next(
                v
                for v in state["viewpoints"].values()
                if v.get("observed_object_revisions", {}).get("2")
                == state["objects"]["2"]["geometry_revision"]
            )
        )
        fresh["stamp_ns"] = node.get_clock().now().nanoseconds
        fresh["observed_candidate_ids"] = [2]
        state["viewpoints"]["after-arrival"] = fresh
        node.on_state(String(data=json.dumps(state)))
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline and not any(
            r.get("status") == "target_visually_confirmed" for r in reports
        ):
            executor.spin_once(timeout_sec=0.05)
        assert any(
            r.get("status") == "target_visually_confirmed" for r in reports
        ), reports

    finally:
        planner.destroy()
        navigator.destroy()
        node.destroy_node()
        probe.destroy_node()
        executor.shutdown()
        rclpy.shutdown()


def test_cancel_while_goal_acceptance_is_pending_waits_for_result():
    from concurrent.futures import Future
    from types import SimpleNamespace

    reports = []
    completed = Future()
    accepted = Future()
    cancels = []
    handle = SimpleNamespace(
        accepted=True,
        get_result_async=lambda: completed,
        cancel_goal_async=lambda: cancels.append(True),
    )
    node = SimpleNamespace(
        cancelled=True,
        busy=True,
        phase="planning",
        active=dict(candidate_id=2),
        awaiting=None,
        report=lambda **value: reports.append(value),
    )
    node.arrived = lambda future: Navigator.arrived(node, future)
    accepted.set_result(handle)
    Navigator.nav_accepted(node, accepted)
    assert node.busy and len(cancels) == 1
    completed.set_result(SimpleNamespace(status=5))
    assert not node.busy and node.awaiting is None
    assert reports[-1]["status"] == "cancelled"


def test_small_grounded_position_refinement_does_not_cancel_navigation():
    from types import SimpleNamespace
    from rob7_scene_graph.task_reasoning import query, validate

    state = json.loads(
        (Path(__file__).parent / "fixtures/task_graph.json").read_bytes()
    )
    packet, _ = query(state, "Find the table")
    decision = validate(state, packet, packet["baseline"])
    node = SimpleNamespace(
        cancelled=False, active=decision, state=state, refinement_tolerance=0.2
    )
    assert Navigator.valid_target(node)
    obj = state["objects"]["2"]
    obj["position"][0] += 0.01
    obj["geometry_revision"] += 1
    fresh = copy.deepcopy(
        next(
            v
            for v in state["viewpoints"].values()
            if "2" in v.get("observed_object_revisions", {})
        )
    )
    fresh["observed_object_revisions"]["2"] = obj["geometry_revision"]
    state["viewpoints"]["refined"] = fresh
    assert Navigator.valid_target(node)
    obj["position"][0] += 0.5
    assert not Navigator.valid_target(node)
