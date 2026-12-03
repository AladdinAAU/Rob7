"""Exercise the actual capture callbacks with sensor/TF outages and real disk writes.

Only ROS scheduling/TF are replaced; camera encoding, archive, workers, transport
validation and spool are the production implementations.
"""
import json
import struct
import sys
import types
from types import SimpleNamespace as NS

import pytest
import numpy as np

from conftest import BINDING
from x30_object_memory.contract import unpack
from x30_observation_client.node import main


def run_client(monkeypatch, tmp_path, scenario, *, lidar_tf=True, camera_tf=True):
    clock = [1_000_000_000]
    calls = []
    params = dict(BINDING, acquisition_timing_confirmed=True,
                  spool_dir=str(tmp_path / "spool"),
                  service_url="http://127.0.0.1:1", scan_duration_s=0.,
                  observation_rate_hz=2.,
                  # these tests are about sampling and grounding, not about skipping frames from the same viewpoint
                  min_translation_m=0., min_rotation_deg=0., max_idle_s=0.)

    class FakeNode:
        def __init__(self, name):
            self.name = name

        def declare_parameter(self, name, default):
            return NS(value=params.get(name, default))

        def create_subscription(self, *args):
            pass

        def create_timer(self, *args):
            pass

        def get_clock(self):
            return NS(now=lambda: NS(nanoseconds=clock[0]))

        def get_logger(self):
            return NS(info=lambda *args: None, warning=lambda *args: None,
                      error=lambda *args: None)

        def destroy_node(self):
            pass

    class FakeBuffer:
        def lookup_transform(self, target, source, stamp, **kwargs):
            calls.append(("camera", stamp.nanoseconds))
            if not camera_tf:
                raise RuntimeError("camera TF unavailable")
            return NS(transform=NS(rotation=NS(x=0, y=0, z=0, w=1),
                                   translation=NS(x=stamp.nanoseconds / 1e9, y=0, z=0)))

        def lookup_transform_full(self, target, target_time, source, source_time, fixed, **kwargs):
            # A cloud TF failure must happen only after the camera save is durable.
            records = list((tmp_path / "spool_archive" / "records").glob("*.json"))
            assert any(json.loads(p.read_text())["stamp_ns"] == target_time.nanoseconds
                       for p in records)
            calls.append(("lidar", target_time.nanoseconds, source_time.nanoseconds))
            if not lidar_tf:
                raise RuntimeError("lidar TF unavailable")
            return NS(transform=NS(rotation=NS(x=0, y=0, z=0, w=1),
                                   translation=NS(x=0, y=0, z=0)))

    def module(name, **values):
        result = types.ModuleType(name)
        result.__dict__.update(values)
        monkeypatch.setitem(sys.modules, name, result)
        return result

    module("rclpy", init=lambda **kw: None, try_shutdown=lambda: None,
           spin=lambda node: scenario(node, clock, calls))
    module("rclpy.node", Node=FakeNode)
    module("rclpy.time", Time=lambda **kw: NS(**kw))
    module("rclpy.duration", Duration=lambda **kw: NS(**kw))
    module("rclpy.qos", qos_profile_sensor_data=None)
    module("sensor_msgs")
    module("sensor_msgs.msg", Image=NS, CameraInfo=NS, PointCloud2=NS)
    module("tf2_ros", Buffer=FakeBuffer, TransformListener=lambda *args: None)
    monkeypatch.setenv("SEMANTIC_MEMORY_TOKEN", "isolated-capture-test-token")
    main()


def sensors(stamp_ns):
    header = NS(stamp=NS(sec=stamp_ns // 1_000_000_000,
                         nanosec=stamp_ns % 1_000_000_000), frame_id="optical")
    image = NS(header=header, width=32, height=32, encoding="bgr8", step=96,
               data=bytes([10, 20, 30]) * 32 * 32)
    info = NS(header=header, width=32, height=32,
              k=np.array([30., 0, 16, 0, 30., 16, 0, 0, 1]), d=[], distortion_model="plumb_bob")
    cloud = NS(header=NS(stamp=header.stamp, frame_id="lidar"), width=1, height=1,
               point_step=12, row_step=12, data=struct.pack("<fff", 0, 0, 2),
               is_bigendian=False,
               fields=[NS(name=n, offset=i * 4, datatype=7, count=1)
                       for i, n in enumerate("xyz")])
    return image, info, cloud


@pytest.mark.parametrize("failure", ["no_lidar", "stale_lidar", "lidar_tf"])
def test_two_hz_rgb_archive_survives_grounding_outage(monkeypatch, tmp_path, failure):
    def scenario(node, clock, calls):
        for i in range(8):
            clock[0] = 1_000_000_000 + i * 500_000_000
            image, info, cloud = sensors(clock[0])
            node.on_info(info)
            if failure == "stale_lidar":
                cloud.header.stamp = sensors(500_000_000)[0].header.stamp
                node.on_scan(cloud)
            node.capture(image)
            node.future.result(timeout=3)
            if failure == "lidar_tf":
                node.on_scan(cloud)
                node.preparation_future.result(timeout=3)
        records = [json.loads(p.read_text()) for p in (node.archive.root / "records").glob("*.json")]
        assert len(records) == node.capture_counts["saved"] == 8
        assert not node.capture_counts["rejected"]
        assert not list(node.spool.root.glob("*.bundle"))
        assert sorted(r["stamp_ns"] for r in records) == [1_000_000_000 + i * 500_000_000 for i in range(8)]
        for row in records:
            assert row["acquisition_T_map_camera"]["stamp_ns"] == row["stamp_ns"]
            assert row["acquisition_T_map_camera"]["matrix"][3] == row["stamp_ns"] / 1e9
            assert row["calibration"]["valid_from_ns"] == row["stamp_ns"]
            assert row["grounding_status_at_capture"] == "deferred"
            assert row["association_status"] == "awaiting_detection"
            assert row["objects"] == []
        if failure == "lidar_tf":
            assert node.capture_counts["grounding_rejected"] == 8
        else:
            assert not any(c[0] == "lidar" for c in calls)
        # Filtering remains independent and cannot erase these samples.
        assert node.archive.select()["captured"] == 8

    run_client(monkeypatch, tmp_path, scenario, lidar_tf=failure != "lidar_tf")


def test_delayed_cloud_uses_saved_camera_identity_and_acquisition_pose(monkeypatch, tmp_path):
    def scenario(node, clock, calls):
        image, info, cloud = sensors(clock[0])
        node.on_info(info)
        node.capture(image)
        node.future.result(timeout=3)
        record = json.loads(next((node.archive.root / "records").glob("*.json")).read_text())
        assert not list(node.spool.root.glob("*.bundle"))
        clock[0] += 150_000_000
        node.on_scan(cloud)
        node.preparation_future.result(timeout=3)
        bundle = unpack(next(node.spool.root.glob("*.bundle")).read_bytes())
        assert bundle.observation_id == record["observation_id"]
        assert bundle.manifest["stamp_ns"] == record["stamp_ns"]
        assert bundle.manifest["T_map_camera"] == record["acquisition_T_map_camera"]
        assert bundle.manifest["calibration"] == record["calibration"]
        assert calls == [("camera", 1_000_000_000), ("lidar", 1_000_000_000, 1_000_000_000)]
        # Repeated scan arrival cannot create a duplicate observation.
        node.on_scan(cloud)
        assert len(list(node.spool.root.glob("*.bundle"))) == 1
        assert node.capture_counts["saved"] == 1

    run_client(monkeypatch, tmp_path, scenario)


def test_two_hz_archive_on_five_hz_camera_does_not_accumulate_rounding_drift(monkeypatch, tmp_path):
    def scenario(node, clock, calls):
        for i in range(25):
            clock[0] = 1_000_000_000 + i * 200_000_000
            image, info, _ = sensors(clock[0])
            node.on_info(info)
            node.capture(image)
            if node.future is not None:
                node.future.result(timeout=3)
        records = [json.loads(p.read_text()) for p in (node.archive.root / 'records').glob('*.json')]
        assert node.capture_counts['saved'] == len(records) == 10
        stamps = sorted(r['stamp_ns'] for r in records)
        assert stamps == [1_000_000_000 + i * 100_000_000 for i in (0, 6, 10, 16, 20, 26, 30, 36, 40, 46)]

    run_client(monkeypatch, tmp_path, scenario)


def test_camera_tf_failure_cannot_fabricate_archive_pose(monkeypatch, tmp_path):
    def scenario(node, clock, calls):
        image, info, _ = sensors(clock[0])
        node.on_info(info)
        node.capture(image)
        node.future.result(timeout=3)
        assert node.capture_counts["rejected"] == 1
        assert not list((node.archive.root / "records").glob("*.json"))
        assert not list(node.spool.root.glob("*.bundle"))

    run_client(monkeypatch, tmp_path, scenario, camera_tf=False)
