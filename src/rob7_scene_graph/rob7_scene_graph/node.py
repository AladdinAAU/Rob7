"""Live ROS adapter. Measurements never wait for Qwen."""

import copy
from concurrent.futures import ThreadPoolExecutor
import json
import time
import uuid
from pathlib import Path

import rclpy
from rcl_interfaces.msg import SetParametersResult
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import String

from .adapters import RoomPair, decode_labels, observation, read_snapshot
from .engine import SceneGraph, canonical, sha, atomic
from .pipeline import Pipeline
from .task_reasoning import TaskReasoner


def task_instruction(raw):
    """Keep plain ROS strings compatible; optionally carry a client correlation ID."""
    if not isinstance(raw, str):
        raise ValueError("Expected a task instruction string")
    client_request_id = None
    instruction = raw
    if raw.lstrip().startswith("{"):
        value = json.loads(raw)
        if not isinstance(value, dict) or set(value) != {"instruction", "client_request_id"}:
            raise ValueError("Expected instruction and client_request_id")
        client_request_id = value["client_request_id"]
        if not isinstance(client_request_id, str) or len(client_request_id) not in (32, 36):
            raise ValueError("client_request_id must be a UUID")
        uuid.UUID(client_request_id)
        instruction = value["instruction"]
    if not isinstance(instruction, str) or not 1 <= len(instruction.strip()) <= 500:
        raise ValueError("instruction must contain 1..500 characters")
    return instruction, client_request_id


class GraphNode(Node):
    """ROS node: feeds observations and room geometry into the SceneGraph, runs Qwen enrichment, answers task instructions."""
    def __init__(self):
        super().__init__("scene_graph")
        defaults = dict(
            binding_json="",
            output_dir="",
            memory_root="",
            poll_period_s=1.0,
            regions_topic="/room_segmentation/regions",
            labels_topic="/room_segmentation/labels",
            observations_topic="/scene_graph/observations",
            state_topic="/scene_graph/state",
            describe_topic="/scene_graph/describe_room",
            result_topic="/scene_graph/semantic_result",
            diagnostics_topic="/scene_graph/diagnostics",
            enrich_topic="/scene_graph/enrich",
            task_topic="/scene_graph/task_instruction",
            task_result_topic="/scene_graph/task_decision",
            task_use_model=False,
            task_timeout_s=300.0,
            task_reasoning_budget_s=15.0,
            task_max_candidates=6,
            enrich_automatically=True,
            enrichment_period_s=3.0,
            region_enrichment_period_s=30.0,
            relation_neighbors=2,
            relation_max_distance_m=3.0,
            agent_timeout_s=20.0,
            agent_history_turns=3,
            relation_geometry_tolerance_m=0.15,
            qwen_enabled=False,
            qwen_base_url="",
            qwen_endpoint_file="",
            qwen_model="qwen3-vl",
            qwen_timeout_s=10.0,
            qwen_max_tokens=192,
            qwen_image_size=448,
        )
        self.p = {k: self.declare_parameter(k, v).value for k, v in defaults.items()}
        if not self.p["output_dir"] or not self.p["binding_json"]:
            raise ValueError(
                "Set output_dir and binding_json for this robot/map/clock epoch"
            )
        if not 0.1 <= self.p["poll_period_s"] <= 60:
            raise ValueError("poll_period_s must be 0.1..60")
        if (
            not 0.1 <= self.p["qwen_timeout_s"] <= 60
            or not 128 <= self.p["qwen_max_tokens"] <= 1024
        ):
            raise ValueError("Qwen timeout/token limit outside supported range")
        if not 224 <= self.p["qwen_image_size"] <= 1024:
            raise ValueError("qwen_image_size must be 224..1024 pixels")
        if not 1 <= self.p["task_timeout_s"] <= 1800:
            raise ValueError("task_timeout_s must be 1..1800 seconds")
        if (
            not 0.1 <= self.p["enrichment_period_s"] <= 60
            or not 1 <= self.p["relation_neighbors"] <= 4
            or not 0 < self.p["relation_max_distance_m"] <= 20
            or not 0 <= self.p["region_enrichment_period_s"] <= 3600
            or not 1 <= self.p["agent_timeout_s"] <= 60
        ):
            raise ValueError("invalid object-agent scheduling limits")
        if (
            not 1 <= self.p["agent_history_turns"] <= 10
            or not 0.01 <= self.p["relation_geometry_tolerance_m"] <= 0.5
        ):
            raise ValueError("invalid agent history or relation geometry tolerance")
        self.binding = json.loads(self.p["binding_json"])
        expected = {
            "robot_id",
            "map_id",
            "map_epoch",
            "localization_revision",
            "clock_domain",
            "clock_epoch",
        }
        if set(self.binding) != expected or any(
            not isinstance(v, str) or not v for v in self.binding.values()
        ):
            raise ValueError(
                "binding_json requires six nonempty identity/clock fields; see README"
            )
        self.graph = SceneGraph(Path(self.p["output_dir"]).expanduser() / "graph.json")
        if self.graph.state["binding"] not in (None, self.binding):
            raise ValueError("Output belongs to another epoch; use a new output_dir")
        self.pair = RoomPair()
        self.last_snapshot = None
        self.last_clock = None
        self.clock_fault = False
        self.counts = dict(accepted=0, rejected=0, last_update_ms=0.0, qwen_requests=0)
        latched = QoSProfile(
            depth=1,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE,
        )
        self.state_pub = self.create_publisher(String, self.p["state_topic"], latched)
        self.result_pub = self.create_publisher(String, self.p["result_topic"], 10)
        self.diag_pub = self.create_publisher(String, self.p["diagnostics_topic"], 10)
        self.enrichment = Pipeline(
            self.graph,
            self.p["output_dir"],
            self.p["memory_root"],
            self.publish,
            lambda result: self.result_pub.publish(String(data=json.dumps(result))),
            automatic=self.p["enrich_automatically"],
            period_s=self.p["enrichment_period_s"],
            region_period_s=self.p["region_enrichment_period_s"],
            neighbors=self.p["relation_neighbors"],
            max_distance_m=self.p["relation_max_distance_m"],
            image_size=self.p["qwen_image_size"],
            history_turns=self.p["agent_history_turns"],
            geometry_tolerance_m=self.p["relation_geometry_tolerance_m"],
            base_url=self.p["qwen_base_url"],
            endpoint_file=self.p["qwen_endpoint_file"],
            model=self.p["qwen_model"],
            timeout_s=self.p["agent_timeout_s"],
            max_tokens=self.p["qwen_max_tokens"],
        )
        self.task_pool = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="task-coordinator"
        )
        self.task_job = None
        self.task_client_request_id = None
        self.task_pub = self.create_publisher(String, self.p["task_result_topic"], 10)
        self.task_reasoner = TaskReasoner(
            self.p["output_dir"],
            self.p["memory_root"],
            max_candidates=self.p["task_max_candidates"],
            reasoning_budget_s=self.p["task_reasoning_budget_s"],
            base_url=self.p["qwen_base_url"],
            endpoint_file=self.p["qwen_endpoint_file"],
            model=self.p["qwen_model"],
            timeout_s=self.p["task_timeout_s"],
            max_tokens=384,
            image_size=self.p["qwen_image_size"],
        )
        self.create_subscription(String, self.p["task_topic"], self.on_task, 10)
        self.create_timer(0.1, self.finish_task)
        self.create_subscription(
            String, self.p["regions_topic"], self.on_regions, latched
        )
        self.create_subscription(Image, self.p["labels_topic"], self.on_labels, latched)
        self.create_subscription(
            String, self.p["observations_topic"], self.on_observation, 10
        )
        self.create_subscription(String, self.p["describe_topic"], self.on_describe, 10)
        self.create_subscription(String, self.p["enrich_topic"], self.on_enrich, 10)
        self.create_timer(self.p["poll_period_s"], self.poll_memory)
        self.create_timer(0.1, self.enrich_tick)
        self.create_timer(1.0, self.diagnostics)
        self.add_on_set_parameters_callback(
            lambda _: SetParametersResult(
                successful=False, reason="Restart node to change configuration"
            )
        )
        self.publish()

    def now(self):
        """Current ROS time in ns; raises if the clock restarted, has not started, or is behind the graph."""
        stamp = self.get_clock().now().nanoseconds
        if self.last_clock is not None and stamp < self.last_clock:
            self.clock_fault = True
        self.last_clock = stamp
        if self.clock_fault:
            raise ValueError("Clock reversed: restart with a new graph and clock_epoch")
        if stamp <= 0:
            raise ValueError("Clock has not started")
        if stamp < self.graph.state["last_stamp_ns"]:
            raise ValueError(
                "Graph is ahead of clock; select a new epoch/output for bag replay"
            )
        return stamp

    def reject(self, exc):
        self.counts["rejected"] += 1
        self.get_logger().warning(str(exc))

    def publish(self):
        """Write objects.json and publish the full graph state on the state topic."""
        objects = [
            dict(
                id=o["id"],
                label=o.get("detector_label"),
                description=(o.get("visual_description") or {}).get("description"),
                position=o.get("position"),
                region_id=o.get("region_id"),
                relations=o.get("functional_relations", []),
            )
            for o in self.graph.state["objects"].values()
        ]
        atomic(
            Path(self.p["output_dir"]).expanduser() / "objects.json",
            dict(revision=self.graph.state["revision"], objects=objects),
        )
        self.state_pub.publish(String(data=canonical(self.graph.state).decode()))

    def ingest(self, kind, payload, event_id, source_stamp):
        """Validate the source stamp, add one event to the graph, publish if it changed."""
        started = time.perf_counter()
        stamp = self.now()
        if type(source_stamp) is not int or source_stamp <= 0 or source_stamp > stamp:
            raise ValueError("Source timestamp is zero/future relative to this clock")
        changed = self.graph.ingest(
            dict(
                kind=kind,
                payload=payload,
                event_id=event_id,
                stamp_ns=stamp,
                binding=self.binding,
            )
        )
        if changed:
            self.counts["accepted"] += 1
            self.publish()
        self.counts["last_update_ms"] = round((time.perf_counter() - started) * 1000, 3)

    def pair_room(self, kind, stamp, value):
        payload = self.pair.add(kind, stamp, value)
        if payload is not None:
            previous = self.graph.state["geometry"]
            if previous and stamp < previous["source_cutoff_ns"]:
                raise ValueError("Room publication timestamp regressed")
            # Repeated latched publication after restart is harmless. A geometry
            # event ID must include its publication time, since masks can recur.
            event_id = "rooms:" + sha(canonical(payload))
            # Availability stamps change on delivery; do not reapply known events.
            if event_id not in self.graph.state["events"]:
                self.ingest("geometry", payload, event_id, stamp)

    def on_regions(self, msg):
        try:
            report = json.loads(msg.data)
            self.pair_room("report", report["stamp_ns"], report)
        except (ValueError, KeyError, TypeError, OSError) as exc:
            self.reject(exc)

    def on_labels(self, msg):
        try:
            if msg.header.frame_id != "map":
                raise ValueError("Labels must use map frame")
            stamp = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
            self.pair_room("image", stamp, decode_labels(msg))
        except (ValueError, KeyError, TypeError, OSError) as exc:
            self.reject(exc)

    def on_observation(self, msg):
        """Accept a normalised observation for the configured binding; future stamps are rejected."""
        try:
            event = json.loads(msg.data)
            if event["kind"] != "observation" or event["binding"] != self.binding:
                raise ValueError("Expected observation for the configured binding")
            # Keep the producer ID/time in the normalized ROS contract. Producer
            # revisions and immutable viewpoints remain validated by the engine.
            self.now()
            if event["stamp_ns"] > self.last_clock:
                raise ValueError("Future observation")
            if self.graph.ingest(event):
                self.counts["accepted"] += 1
                self.publish()
        except (ValueError, KeyError, TypeError, OSError) as exc:
            self.reject(exc)

    def poll_memory(self):
        """Ingest the object-memory snapshot from disk when it changed since the last poll."""
        if not self.p["memory_root"]:
            return
        try:
            key, snapshot = read_snapshot(Path(self.p["memory_root"]).expanduser())
            if key == self.last_snapshot:
                return
            if snapshot["binding"] != self.binding:
                raise ValueError("Object memory belongs to another map/clock epoch")
            event_id = "memory:" + key
            if event_id not in self.graph.state["events"]:
                self.ingest(
                    "observation",
                    observation(snapshot),
                    event_id,
                    snapshot["last_stamp_ns"],
                )
            self.last_snapshot = key
        except (ValueError, KeyError, TypeError, OSError) as exc:
            self.reject(exc)

    def on_describe(self, msg):
        """Handle a request to (re)describe a room with the region describer."""
        try:
            self.now()
            if not self.p["qwen_enabled"]:
                raise ValueError(
                    "Enable qwen_enabled before requesting region enrichment"
                )
            if not self.graph.state["geometry"]:
                raise ValueError(
                    "Region enrichment requires room geometry and described objects"
                )
            self.enrichment.request_regions(msg.data.strip(), rerun=True)
            result = dict(
                status="submitted", agent="region_describer", region_id=msg.data.strip()
            )
        except (ValueError, KeyError, TypeError, OSError) as exc:
            result = dict(status="rejected", agent="region_describer", error=str(exc))
        self.result_pub.publish(String(data=json.dumps(result)))

    def diagnostics(self):
        """Publish node counters on the diagnostics topic."""
        self.diag_pub.publish(
            String(
                data=json.dumps(
                    dict(
                        self.counts,
                        revision=self.graph.state["revision"],
                        qwen_busy=bool(self.enrichment.pending),
                        enrichment_threads_busy=sorted(self.enrichment.pending),
                        named_regions=sum(
                            r.get("semantic_hypothesis", {}).get("status")
                            == "hypothesis"
                            for r in self.graph.state["regions"].values()
                        ),
                        object_agent_threads_busy=sorted(self.enrichment.pending),
                        object_agent_failures=len(self.enrichment.failed),
                        described_objects=sum(
                            o.get("visual_description", {}).get("status")
                            == "hypothesis"
                            for o in self.graph.state["objects"].values()
                        ),
                        visible_surface_voxels=self.graph.state.get(
                            "coverage_summary", {}
                        ).get("visible_surface_voxels", 0),
                        clock_fault=self.clock_fault,
                        objects=len(self.graph.state["objects"]),
                        viewpoints=len(self.graph.state["viewpoints"]),
                        unassigned_objects=sum(
                            o.get("region_id") is None
                            for o in self.graph.state["objects"].values()
                        ),
                        ambiguous_objects=sum(
                            bool(o.get("upstream_ambiguous"))
                            for o in self.graph.state["objects"].values()
                        ),
                        active_rooms=sum(
                            r["status"] != "retired"
                            for r in self.graph.state["regions"].values()
                        ),
                    )
                )
            )
        )

    def destroy_node(self):
        self.task_pool.shutdown(wait=True, cancel_futures=True)
        self.task_reasoner.close()
        self.enrichment.close()
        return super().destroy_node()

    def _publish_task_result(self, result, client_request_id=None):
        if client_request_id is not None:
            result = dict(result, client_request_id=client_request_id)
        self.task_pub.publish(String(data=json.dumps(result)))

    def on_task(self, msg):
        """Start a task instruction on a worker thread; refused while a previous one is pending."""
        client_request_id = None
        try:
            instruction, client_request_id = task_instruction(msg.data)
            self.now()
            if self.p["task_use_model"] and not self.p["qwen_enabled"]:
                raise ValueError(
                    "task_use_model requires qwen_enabled; offline mode is default"
                )
            if self.task_job is not None or self.task_reasoner.pending is not None:
                raise ValueError("task reasoner busy")
            snapshot = copy.deepcopy(self.graph.state)

            def reason():
                intent, _ = (
                    self.task_reasoner.interpret_instruction(snapshot, instruction)
                    if self.p["task_use_model"]
                    else (None, None)
                )
                request_id = self.task_reasoner.submit(
                    snapshot,
                    instruction,
                    use_model=self.p["task_use_model"],
                    intent_override=intent,
                )
                if client_request_id is not None:
                    self.task_reasoner.pending["client_request_id"] = client_request_id
                return request_id

            self.task_client_request_id = client_request_id
            self.task_job = self.task_pool.submit(reason)
            result = dict(status="submitted", dry_run=True)
        except (ValueError, KeyError, TypeError, OSError) as exc:
            result = dict(status="rejected", error=str(exc), dry_run=True)
        self._publish_task_result(result, client_request_id)

    def finish_task(self):
        """Publish the result (or error) of the task job once it has finished."""
        if self.task_job is not None:
            if not self.task_job.done():
                return
            future, self.task_job = self.task_job, None
            try:
                future.result()
            except Exception as exc:
                self._publish_task_result(
                    dict(status="rejected", error=str(exc), dry_run=True),
                    self.task_client_request_id,
                )
                self.task_client_request_id = None
                return
        if self.task_reasoner.pending is None:
            return
        try:
            self.now()
        except ValueError as exc:
            packet = self.task_reasoner.pending
            self.task_reasoner.pending = None
            self.task_reasoner._save(packet, status="rejected", error=str(exc))
            self._publish_task_result(
                dict(
                    status="rejected", request_id=packet["request_id"],
                    error=str(exc), dry_run=True,
                ),
                self.task_client_request_id,
            )
            self.task_client_request_id = None
            return
        result = self.task_reasoner.finish(self.graph.state)
        if result is not None:
            self._publish_task_result(result, self.task_client_request_id)
            self.task_client_request_id = None

    def on_enrich(self, msg):
        """Handle an object-enrichment request ('retry' or a rerun) for the agents."""
        try:
            self.now()
            if not self.p["qwen_enabled"]:
                raise ValueError("Enable qwen_enabled before requesting object agents")
            self.enrichment.request(msg.data.strip(), rerun=msg.data.strip() != "retry")
            self.result_pub.publish(
                String(
                    data=json.dumps(
                        dict(status="submitted", agent="pipeline", request=msg.data)
                    )
                )
            )
        except (ValueError, TypeError, OSError) as exc:
            self.result_pub.publish(
                String(
                    data=json.dumps(
                        dict(status="rejected", agent="pipeline", error=str(exc))
                    )
                )
            )

    def enrich_tick(self):
        enabled = self.p["qwen_enabled"] and not self.clock_fault
        if enabled:
            try:
                self.now()
            except ValueError:
                enabled = False
        self.enrichment.tick(enabled)


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = GraphNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
