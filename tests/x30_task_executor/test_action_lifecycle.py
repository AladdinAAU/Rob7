"""Deterministic action futures exercise races that a fast fake server can miss."""
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import rclpy
from rob7_msgs.msg import CustomGoal, GoalArray
from std_msgs.msg import String

from x30_task_executor.node import TaskExecutor


def ready(value):
    future = Future()
    future.set_result(value)
    return future


@pytest.fixture
def rig():
    rclpy.init()
    node = TaskExecutor()
    acceptance = Future()
    node.nav = Mock()
    node.nav.wait_for_server.return_value = True
    node.nav.send_goal_async.return_value = acceptance
    result = Future()
    handle = Mock(accepted=True)
    handle.get_result_async.return_value = result
    handle.cancel_goal_async.return_value = ready(SimpleNamespace(goals_canceling=[1]))
    try:
        yield node, acceptance, result, handle
    finally:
        node.destroy_node()
        rclpy.shutdown()


def route(*names):
    array = GoalArray()
    for name in names:
        goal = CustomGoal(goalid=name)
        goal.goal.header.frame_id = 'map'
        goal.goal.pose.orientation.w = 1.0
        array.goals.append(goal)
    return array


def test_cancel_before_acceptance_can_complete_and_accept_a_new_route(rig):
    node, acceptance, result, handle = rig
    node.on_goals(route('A', 'B'))
    node.on_cancel(String(data='A'))
    acceptance.set_result(handle)
    handle.cancel_goal_async.assert_called_once()
    result.set_result(SimpleNamespace(status=5))
    assert node.queue.active is None and not node.queue.pending
    assert not node._cancelling
    node.nav.send_goal_async.return_value = Future()
    node.on_goals(route('C'))
    assert node.queue.active[0] == 'C'


def test_rejected_first_goal_drops_remaining_route(rig):
    node, acceptance, _, _ = rig
    node.on_goals(route('A', 'B'))
    acceptance.set_result(SimpleNamespace(accepted=False))
    assert node.queue.active is None and not node.queue.pending
    assert node.nav.send_goal_async.call_count == 1


def test_old_failure_does_not_drop_replacement_route(rig):
    node, acceptance, result, handle = rig
    node.on_goals(route('A', 'B'))
    acceptance.set_result(handle)
    node.on_goals(route('C'))
    node.nav.send_goal_async.return_value = Future()
    result.set_result(SimpleNamespace(status=6))
    assert node.queue.active[0] == 'C'
    assert node.nav.send_goal_async.call_count == 2


def test_cancel_wait_prevents_later_navigation(rig):
    node, _, _, _ = rig
    node.on_tasks(String(data='[{"action":"wait","duration_seconds":10},'
                             '{"action":"reach","destination":{"name":"A","x":1,"y":2}}]'))
    assert node._wait_timer is not None
    node.on_cancel(String(data='wait'))
    assert node._wait_timer is None
    assert node.queue.active is None and not node.queue.pending
    node.nav.send_goal_async.assert_not_called()
