"""Verify ROS query wiring without starting ROS, HTTP servers or model clients."""

import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest

from rob7_scene_graph_viewer.server import product_answer


@pytest.fixture
def make_viewer(monkeypatch):
    overrides = {}
    clock = [100.0]

    class String:
        def __init__(self, data=""):
            self.data = data

    class Publisher:
        def __init__(self):
            self.messages = []

        def publish(self, message):
            self.messages.append(message)

    class FakeNode:
        def __init__(self, name):
            self.publishers, self.subscriptions, self.warnings = {}, {}, []

        def declare_parameter(self, name, value):
            return SimpleNamespace(value=overrides.get(name, value))

        def create_publisher(self, message_type, topic, qos):
            publisher = Publisher()
            self.publishers[topic] = publisher
            return publisher

        def create_subscription(self, message_type, topic, callback, qos):
            self.subscriptions[topic] = callback

        def create_timer(self, *args):
            pass

        def add_on_set_parameters_callback(self, callback):
            pass

        def get_logger(self):
            return SimpleNamespace(info=lambda message: None, warning=self.warnings.append)

        def destroy_node(self):
            return True

    for name in ("rclpy", "rclpy.node", "rclpy.qos", "rcl_interfaces", "rcl_interfaces.msg", "std_msgs", "std_msgs.msg",
                 "nav_msgs", "nav_msgs.msg", "tf2_ros"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    sys.modules["nav_msgs.msg"].OccupancyGrid = sys.modules["nav_msgs.msg"].Path = object
    sys.modules["tf2_ros"].Buffer = lambda: None
    sys.modules["tf2_ros"].TransformListener = lambda buffer, node: None
    sys.modules["tf2_ros"].TransformException = Exception
    sys.modules["rclpy.node"].Node = FakeNode
    sys.modules["rclpy.qos"].DurabilityPolicy = SimpleNamespace(TRANSIENT_LOCAL=1)
    sys.modules["rclpy.qos"].ReliabilityPolicy = SimpleNamespace(RELIABLE=1)
    sys.modules["rclpy.qos"].QoSProfile = lambda **kwargs: SimpleNamespace(**kwargs)
    sys.modules["rcl_interfaces.msg"].SetParametersResult = lambda **kwargs: SimpleNamespace(**kwargs)
    sys.modules["std_msgs.msg"].String = String
    path = Path(__file__).resolve().parents[2] / 'src' / 'rob7_scene_graph_viewer' / "rob7_scene_graph_viewer" / "node.py"
    spec = importlib.util.spec_from_file_location("rob7_scene_graph_viewer._live_bridge_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    class FakeServer:
        def __init__(self, address, handler):
            self.address, self.server_port = address, address[1]

        def serve_forever(self):
            pass

        def shutdown(self):
            pass

        def server_close(self):
            pass

    class FakeThread:
        def __init__(self, **kwargs):
            pass

        def start(self):
            pass

        def join(self, timeout=None):
            pass

    monkeypatch.setattr(module, "ThreadingHTTPServer", FakeServer)
    monkeypatch.setattr(module, "threading", SimpleNamespace(Thread=FakeThread))
    monkeypatch.setattr(module, "time", SimpleNamespace(monotonic=lambda: clock[0]))

    def create(**params):
        overrides.clear()
        overrides.update(params)
        node = module.ViewerNode()
        node._test_clock = clock
        return node, String

    return create


def test_live_query_is_queued_and_completed_answer_survives_background_reports(make_viewer):
    node, String = make_viewer()
    assert node.server.address == ("127.0.0.1", 8133)
    assert node.view.use_model is False
    assert node.view.tasks.reasoning_budget_s == 15
    assert node.view.request_room is None and node.view.request_enrich is None
    assert set(node.publishers) == {
        "/scene_graph/describe_room", "/scene_graph/enrich", "/scene_graph/task_instruction"
    }
    node.on_result(String(data='{"status":"hypothesis_applied"}'))
    assert json.loads(node.view.result)["status"] == "hypothesis_applied"
    node.view.request_task("Find food")
    assert json.loads(node.view.result)["status"] == "running"
    assert not node.task_publisher.messages
    node.forward()
    envelope = json.loads(node.task_publisher.messages[0].data)
    assert envelope["instruction"] == "Find food"
    client_id = envelope["client_request_id"]
    node.subscriptions["/scene_graph/task_decision"](String(data=json.dumps(dict(
        status="submitted", dry_run=True, client_request_id=client_id
    ))))
    assert product_answer(json.loads(node.view.result))["status"] == "running"
    decision = dict(
        outcome="search_suggested", reply="I can inspect the refrigerator for food.", client_request_id=client_id,
        candidate_id=None, target_position=None, search_candidate_id=205,
        search_recommendation=dict(candidate_id=205, action="inspect_for_goal", last_known_position=[1, 2, 0]),
    )
    node.subscriptions["/scene_graph/task_decision"](String(data=json.dumps(decision)))
    final = node.view.result
    node.on_result(String(data='{"agent":"region_describer","status":"hypothesis_applied"}'))
    assert node.view.result == final
    assert json.loads(node.view.semantic_result)["agent"] == "region_describer"
    answer = product_answer(json.loads(final))
    assert answer["reply"] == decision["reply"]
    assert answer["waypoint"]["position"] == [1, 2, 0]
    assert answer["waypoint"]["navigation_validated"] is False
    assert json.loads(final)["target_position"] is None
    assert node.destroy_node() is True


@pytest.mark.parametrize("model_enabled,qwen_enabled,expected", [
    (False, False, False), (True, False, False), (False, True, False), (True, True, True),
])
def test_model_capability_uses_explicit_mirrored_parameters(make_viewer, model_enabled, qwen_enabled, expected):
    node, _ = make_viewer(
        task_use_model=model_enabled, qwen_enabled=qwen_enabled,
        task_reasoning_budget_s=12.0, task_max_candidates=4, task_timeout_s=30.0,
        http_bind_address="0.0.0.0",
    )
    assert node.view.use_model is expected
    assert node.view.tasks.strategy == "layered" and node.view.tasks.max_model_calls == 2
    assert node.view.tasks.reasoning_budget_s == 12 and node.view.tasks.max_candidates == 4
    assert node.view.task_timeout_s == 30
    assert node.server.address == ("0.0.0.0", 8133)
    assert (node.view.request_room is not None) is qwen_enabled
    assert (node.view.request_enrich is not None) is qwen_enabled


def test_queue_overflow_and_invalid_result_preserve_existing_answer(make_viewer):
    node, String = make_viewer(qwen_enabled=True)
    node.on_result(String(data='{"status":"cached"}'))
    original = node.view.result
    for _ in range(4):
        node.request_room("room:1")
    with pytest.raises(ValueError, match="queue full"):
        node.request_task("Find food")
    assert node.view.result == original and node._task_result_owned is False
    node.forward()
    assert node.publisher.messages[0].data == "room:1"
    node.on_task_result(String(data="[]"))
    assert node.view.result == original and node.warnings


def test_watchdog_and_request_ids_block_late_stale_or_uncorrelated_replies(make_viewer):
    node, String = make_viewer()
    node.request_task("Find food")
    old_id, deadline = node._client_request_id, node._task_deadline
    node.forward()
    with pytest.raises(ValueError, match="already pending"):
        node.request_task("Find water")
    node._test_clock[0] += 8
    node.on_task_result(String(data=json.dumps(dict(status="submitted", client_request_id=old_id))))
    assert node._task_deadline == deadline  # acknowledgements do not restart the budget
    node._test_clock[0] = deadline + 0.1
    node.forward()
    timeout = node.view.result
    assert product_answer(json.loads(timeout))["waypoint"] is None
    assert "Is mapping still running?" in product_answer(json.loads(timeout))["reply"]
    late = dict(outcome="target_selected", candidate_id=1, target_position=[9, 9, 0],
                reply="Old answer", client_request_id=old_id)
    node.on_task_result(String(data=json.dumps(late)))
    assert node.view.result == timeout
    node.request_task("Find water")
    current_id = node._client_request_id
    assert current_id != old_id
    pending = node.view.result
    node.on_task_result(String(data=json.dumps(late)))
    node.on_task_result(String(data='{"outcome":"need_clarification","reply":"Uncorrelated"}'))
    assert node.view.result == pending and node._client_request_id == current_id
    rejection = dict(status="rejected", error="task reasoner busy", dry_run=True,
                     client_request_id=current_id)
    node.on_task_result(String(data=json.dumps(rejection)))
    assert json.loads(node.view.result) == rejection
    assert node._client_request_id is None and node._task_deadline is None
    assert product_answer(rejection)["waypoint"] is None


def test_watchdog_drops_a_queued_task_before_it_can_be_published(make_viewer):
    node, _ = make_viewer()
    node.request_task("Find food")
    node._test_clock[0] = node._task_deadline + 0.1
    node.forward()
    assert not node.task_publisher.messages
    assert json.loads(node.view.result)["source"] == "viewer_timeout"
