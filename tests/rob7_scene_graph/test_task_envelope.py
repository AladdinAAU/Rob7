"""Correlate optional viewer requests without changing plain ROS instruction strings."""

from concurrent.futures import Future
import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest


@pytest.fixture
def bridge(monkeypatch):
    for name in ("rclpy", "rclpy.node", "rclpy.qos", "rcl_interfaces", "rcl_interfaces.msg", "sensor_msgs", "sensor_msgs.msg", "std_msgs", "std_msgs.msg"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    sys.modules["rclpy.node"].Node = object
    sys.modules["rclpy.qos"].DurabilityPolicy = SimpleNamespace(TRANSIENT_LOCAL=1)
    sys.modules["rclpy.qos"].ReliabilityPolicy = SimpleNamespace(RELIABLE=1)
    sys.modules["rclpy.qos"].QoSProfile = lambda **kwargs: SimpleNamespace(**kwargs)
    sys.modules["rcl_interfaces.msg"].SetParametersResult = lambda **kwargs: SimpleNamespace(**kwargs)
    sys.modules["sensor_msgs.msg"].Image = object
    sys.modules["std_msgs.msg"].String = lambda data="": SimpleNamespace(data=data)
    path = Path(__file__).resolve().parents[2] / 'src' / 'rob7_scene_graph' / "rob7_scene_graph" / "node.py"
    spec = importlib.util.spec_from_file_location("rob7_scene_graph._envelope_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    class Reasoner:
        def __init__(self):
            self.pending, self.calls = None, []

        def submit(self, state, instruction, **kwargs):
            self.calls.append(instruction)
            self.pending = {"request_id": "task:fixture"}
            return "task:fixture"

        def finish(self, state):
            self.pending = None
            return dict(outcome="need_clarification", candidate_id=None, reply="Which room should I check?")

    class Pool:
        def submit(self, fn):
            future = Future()
            try:
                future.set_result(fn())
            except Exception as exc:
                future.set_exception(exc)
            return future

    node = object.__new__(module.GraphNode)
    node.p = dict(task_use_model=False, qwen_enabled=False)
    node.graph = SimpleNamespace(state={})
    node.task_reasoner = Reasoner()
    node.task_job = None
    node.task_client_request_id = None
    node.task_pool = Pool()
    node.now = lambda: 1
    node.published = []
    node.task_pub = SimpleNamespace(publish=lambda msg: node.published.append(json.loads(msg.data)))
    return module, node


def test_envelope_is_decoded_and_submitted_final_and_busy_results_echo_client_id(bridge):
    _, node = bridge
    first, second = "a" * 32, "b" * 32
    node.on_task(SimpleNamespace(data=json.dumps(dict(instruction="Find food", client_request_id=first))))
    assert node.task_reasoner.calls == ["Find food"]
    assert node.task_reasoner.pending["client_request_id"] == first
    assert node.published[-1] == dict(status="submitted", dry_run=True, client_request_id=first)
    node.on_task(SimpleNamespace(data=json.dumps(dict(instruction="Find water", client_request_id=second))))
    assert node.published[-1] == dict(status="rejected", error="task reasoner busy", dry_run=True, client_request_id=second)
    assert node.task_client_request_id == first and node.task_reasoner.calls == ["Find food"]
    node.finish_task()
    assert node.published[-1]["client_request_id"] == first
    assert node.published[-1]["outcome"] == "need_clarification"
    assert node.task_client_request_id is None


def test_plain_ros_instruction_and_output_remain_compatible(bridge):
    module, node = bridge
    assert module.task_instruction("Find food") == ("Find food", None)
    node.on_task(SimpleNamespace(data="Find food"))
    assert node.published[-1] == dict(status="submitted", dry_run=True)
    node.finish_task()
    assert node.task_reasoner.calls == ["Find food"]
    assert "client_request_id" not in node.published[-1]


def test_pending_reasoner_is_busy_even_after_coordinator_future_was_cleared(bridge):
    _, node = bridge
    node.task_reasoner.pending = {"request_id": "task:earlier"}
    client_id = "c" * 32
    node.on_task(SimpleNamespace(data=json.dumps(dict(instruction="Find food", client_request_id=client_id))))
    assert node.published[-1]["client_request_id"] == client_id
    assert node.published[-1]["error"] == "task reasoner busy"
    assert not node.task_reasoner.calls


@pytest.mark.parametrize("raw", [
    '{"instruction":"Find food","client_request_id":"invalid"}',
    '{"instruction":"Find food","client_request_id":"' + 'a' * 32 + '","unexpected":1}',
    '{"instruction":"","client_request_id":"' + 'a' * 32 + '"}',
    "a" * 501,
])
def test_invalid_envelope_or_instruction_is_rejected(bridge, raw):
    module, _ = bridge
    with pytest.raises(ValueError):
        module.task_instruction(raw)
