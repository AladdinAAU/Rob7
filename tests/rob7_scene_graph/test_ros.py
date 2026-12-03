"""Exercise DDS integration and verify that slow inference does not block geometry."""

# ruff: noqa: E402
import json
import threading
import time

import numpy as np
import pytest

rclpy = pytest.importorskip("rclpy")
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rob7_scene_graph.node import GraphNode
from rob7_scene_graph_viewer.node import ViewerNode
from sensor_msgs.msg import Image
from std_msgs.msg import String
from test_adapters import report
from test_engine import BINDING


def test_dds_geometry_keeps_up_while_qwen_is_pending(tmp_path, monkeypatch):
    binding = json.dumps(BINDING, separators=(",", ":"))
    rclpy.init(
        args=[
            "--ros-args",
            "-p",
            f"binding_json:='{binding}'",
            "-p",
            f"output_dir:={tmp_path}",
            "-p",
            "qwen_enabled:=true",
            "-p",
            "enrich_automatically:=false",
            "-p",
            "port:=0",
        ]
    )
    graph = GraphNode()
    viewer = ViewerNode()
    probe = Node("scene_graph_probe")
    executor = SingleThreadedExecutor()
    for node in (graph, viewer, probe):
        executor.add_node(node)
    qos = QoSProfile(
        depth=1,
        durability=DurabilityPolicy.TRANSIENT_LOCAL,
        reliability=ReliabilityPolicy.RELIABLE,
    )
    regions = probe.create_publisher(String, "/room_segmentation/regions", qos)
    labels = probe.create_publisher(Image, "/room_segmentation/labels", qos)
    requests = probe.create_publisher(String, "/scene_graph/describe_room", 10)
    results = []
    probe.create_subscription(
        String,
        "/scene_graph/semantic_result",
        lambda m: results.append(json.loads(m.data)),
        10,
    )

    def spin_until(predicate, seconds=3):
        deadline = time.monotonic() + seconds
        while not predicate() and time.monotonic() < deadline:
            executor.spin_once(timeout_sec=0.02)
        assert predicate(), dict(
            results=results,
            rooms=graph.graph.state["regions"],
            objects=graph.graph.state["objects"],
            pending=graph.enrichment.pending,
            failed=graph.enrichment.failed,
        )

    def publish_room():
        stamp = probe.get_clock().now().to_msg()
        ns = stamp.sec * 1_000_000_000 + stamp.nanosec
        data = report(ns)
        image = Image()
        image.header.stamp = stamp
        image.header.frame_id = "map"
        image.encoding = "32SC1"
        image.height, image.width, image.step = 1, 2, 8
        image.data = np.array([[1, 0]], dtype="<i4").tobytes()
        regions.publish(String(data=json.dumps(data)))
        labels.publish(image)

    release = threading.Event()
    started = threading.Event()

    def slow_inference(*_args, **_kwargs):
        started.set()
        if not release.wait(timeout=4):
            raise TimeoutError("test inference not released")
        return (
            dict(
                category="living room",
                description="A partial living room view.",
                confidence="medium",
            ),
            {},
        )

    graph.enrichment.agents["region_describer"].client = slow_inference
    monkeypatch.setattr("rob7_scene_graph.agents.images", lambda *args: [])
    try:
        # Discovery can take a moment; repeat a timestamped measurement until received.
        deadline = time.monotonic() + 4
        while not graph.graph.state["geometry"] and time.monotonic() < deadline:
            publish_room()
            for _ in range(5):
                executor.spin_once(timeout_sec=0.02)
        assert graph.graph.state["geometry"]
        stamp = probe.get_clock().now().nanoseconds
        graph.ingest(
            "observation",
            dict(
                objects=[
                    dict(
                        id=1,
                        position=[0.5, 0.5, 0],
                        geometry_revision=1,
                        crop_blobs=["b" * 64],
                    )
                ],
                viewpoints=[
                    dict(
                        id="front",
                        stamp_ns=stamp,
                        camera_position=[0.5, 0.5, 0],
                        observed_candidate_ids=[],
                        frame_blob="a" * 64,
                    )
                ],
            ),
            "view1",
            stamp,
        )
        from rob7_scene_graph.enrichment import description_job, apply_result

        packet, refs, spec = description_job(graph.graph.state, 1)
        apply_result(
            graph.graph,
            packet,
            dict(
                category="chair",
                description="A wooden chair.",
                attributes=[],
                extent="whole",
                confidence="medium",
            ),
            spec,
        )
        graph.p["memory_root"] = str(tmp_path / "media")
        graph.enrichment.memory_root = graph.p["memory_root"]
        requests.publish(String(data="room:1"))
        spin_until(started.is_set, seconds=5)
        baseline = graph.graph.state["revision"]
        publish_room()
        spin_until(lambda: graph.graph.state["revision"] > baseline)
        assert (
            "region_describer" in graph.enrichment.pending
            and not graph.enrichment.pending["region_describer"][0].done()
        )
        # A second request is rejected promptly, rather than queued behind Qwen.
        requests.publish(String(data="room:1"))
        spin_until(lambda: any("busy" in r.get("error", "") for r in results))
        release.set()
        spin_until(
            lambda: any(r.get("status") == "hypothesis_applied" for r in results)
        )
        spin_until(
            lambda: json.loads(viewer.view.graph()).get("revision")
            == graph.graph.state["revision"]
        )
        assert graph.graph.state["regions"]["room:1"]["semantic_hypothesis"]
    finally:
        release.set()
        executor.shutdown()
        for node in (probe, viewer, graph):
            node.destroy_node()
        rclpy.try_shutdown()
